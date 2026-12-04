"""Separate YOLO and VLM processes: python backend/service.py yolo|vlm."""
import argparse
import base64
from collections import Counter
from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".model-cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo-config"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
from fastapi import FastAPI, HTTPException
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import torch
import uvicorn

CONFIG = json.loads((ROOT / "local-config.json").read_text())
ROLE = os.environ.get("MODEL_SERVICE", "yolo")
runtime = {}
model_lock = threading.Lock()


class FrameRequest(BaseModel):
    image_base64: str = Field(min_length=1, max_length=16_000_000)
    conf_threshold: float = Field(default=CONFIG.get("confidenceThreshold", .25), ge=0, le=1)
    iou_threshold: float = Field(default=0.45, ge=0, le=1)


class Box(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(ge=0, le=1)
    h: float = Field(ge=0, le=1)


class Detection(BaseModel):
    id: int
    label: str = Field(max_length=100)
    confidence: float = Field(ge=0, le=1)
    bbox: Box


class AnalysisRequest(FrameRequest):
    frame_id: int | None = Field(default=None, ge=0)
    video_time: float | None = Field(default=None, ge=0)
    detections: list[Detection] = Field(default_factory=list, max_length=500)
    custom_instruction: str = Field(default="", max_length=4000)


def decode_image(encoded):
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError("Image exceeds 20 megapixels")
            return image.convert("RGB")
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, "Invalid base64 image") from exc


def zone_for(box):
    center = box.x + box.w / 2
    return "Left Lateral" if center < .33 else "Right Lateral" if center > .67 else "Central"


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(4)
    device = CONFIG.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Install CUDA PyTorch or set device=cpu.")
    runtime["device"] = device
    if ROLE == "yolo":
        from ultralytics import YOLO
        weights = (ROOT / CONFIG["yoloWeights"]).resolve()
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model = YOLO(str(weights))
        model.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=device,
                      imgsz=CONFIG["imageSize"], half=device == "cuda", verbose=False)
        runtime.update(model=model, model_name=weights.name, weights=str(weights), classes=model.names)
    else:
        from transformers import AutoProcessor, AutoModelForVision2Seq
        model_id = CONFIG["vlmModel"]
        # Models are downloaded explicitly by download_models.py, never during a request.
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        processor.image_processor.size = {"longest_edge": 512}
        processor.image_processor.do_image_splitting = False
        model = AutoModelForVision2Seq.from_pretrained(
            model_id, local_files_only=True, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(device).eval()
        runtime.update(model=model, processor=processor, model_name=model_id)
        generate_narrative(Image.new("RGB", (512, 512)), "Describe the image briefly.", max_tokens=2)
    runtime["ready"] = True
    print(f"READY {ROLE}: {runtime['model_name']} on {device}", flush=True)
    yield
    runtime.clear()


app = FastAPI(title="ClassSense Local Inference", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "ready": runtime.get("ready", False), "service": ROLE,
            "model": runtime.get("model_name"), "device": runtime.get("device"),
            "weights": runtime.get("weights"), "classes": runtime.get("classes"),
            "requests": runtime.get("requests", 0), "last_inference_ms": runtime.get("last_ms"),
            "image_size": CONFIG["imageSize"] if ROLE == "yolo" else 512,
            "pid": os.getpid(), "project_root": str(ROOT)}


@app.post("/predict")
def predict(body: FrameRequest):
    if ROLE != "yolo":
        raise HTTPException(404, "Use the YOLO service")
    image = cv2.cvtColor(np.asarray(decode_image(body.image_base64)), cv2.COLOR_RGB2BGR)
    # Reject overload instead of building an unbounded stale-frame queue.
    if not model_lock.acquire(blocking=False):
        raise HTTPException(429, "YOLO is busy; send the latest frame after the current request")
    try:
        started = time.perf_counter()
        with torch.inference_mode():
            result = runtime["model"].predict(image, conf=body.conf_threshold, iou=body.iou_threshold,
                device=runtime["device"], imgsz=CONFIG["imageSize"],
                half=runtime["device"] == "cuda", verbose=False)[0]
        detections = []
        for idx, (xyxy, cls, confidence) in enumerate(zip(
            result.boxes.xyxyn.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()
        )):
            x1, y1, x2, y2 = [max(0., min(1., v)) for v in xyxy]
            box = Box(x=x1, y=y1, w=max(0., x2-x1), h=max(0., y2-y1))
            detections.append({"id": idx + 1, "label": result.names[int(cls)],
                "confidence": confidence, "bbox": box.model_dump(), "zone": zone_for(box)})
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        runtime["requests"] = runtime.get("requests", 0) + 1
        runtime["last_ms"] = elapsed
        return {"detections": detections, "inference_ms": elapsed,
                "model_name": runtime["model_name"], "weights": runtime["weights"]}
    finally:
        model_lock.release()


def generate_narrative(image, instruction, max_tokens=None):
    # Preserve aspect ratio and cap visual tokens for low-latency generation.
    image.thumbnail((512, 512))
    processor, model = runtime["processor"], runtime["model"]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(runtime["device"])
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_tokens or CONFIG["vlmMaxTokens"], do_sample=False,
                                repetition_penalty=1.1)
    return processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


@app.post("/analyze")
def analyze(body: AnalysisRequest):
    if ROLE != "vlm":
        raise HTTPException(404, "Use the VLM service")
    image = decode_image(body.image_base64)
    if not model_lock.acquire(blocking=False):
        raise HTTPException(429, "VLM is busy; retain only the latest frame")
    try:
        started = time.perf_counter()
        counts = Counter(d.label for d in body.detections)
        summary = ", ".join(f"{count} {label}" for label, count in counts.items()) or "0 detections"
        zones = []
        for zone in ("Left Lateral", "Central", "Right Lateral"):
            local = Counter(d.label for d in body.detections if zone_for(d.bbox) == zone)
            if local:
                zones.append({"zone": zone, "observation": ", ".join(f"{v} {k}" for k, v in local.items()),
                              "activityLevel": "Observed"})
        prompt = (f"YOLO detections: {summary}. Describe these detected classroom behaviors in two short sentences. "
                  "Use the image as context. Do not invent counts or additional behaviors. " + body.custom_instruction)
        if not body.detections:
            prompt = ("Describe the visible scene in one short sentence. The behavior detector returned no detections. "
                      "Do not assign behavior labels, counts, or engagement levels.")
        narrative = generate_narrative(image, prompt)
        if not body.detections:
            narrative = "YOLO: 0 detections. Visual context only (VLM, not verified by YOLO): " + narrative
        # Explicit heuristic, not a measured learning outcome or a fabricated VLM score.
        active = sum(
            count
            for label, count in counts.items()
            if label.lower() in {"hand-raising", "read", "reading", "write", "writing", "blackboard-writing"}
        )
        score = round(active / len(body.detections), 3) if body.detections else None
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        runtime["requests"] = runtime.get("requests", 0) + 1
        runtime["last_ms"] = elapsed
        return {"analysis": {"engagementScore": score,
            "engagementLevel": "No detections" if score is None else "High" if score >= .7 else "Moderate" if score >= .45 else "Low",
            "narrativeSummary": narrative, "behaviorDistributionSummary": summary,
            "spatialPatterns": zones,
            "actionableInsights": ["Score = fraction of YOLO detections labeled hand-raising, reading or writing; a heuristic, not a validated engagement measure."]},
            "promptText": prompt, "modelUsed": CONFIG["vlmModel"] + " (local backend)",
            "latencyMs": elapsed, "inferencePerformed": True,
            "frameId": body.frame_id, "videoTime": body.video_time,
            "grounding": "yolo-detections" if body.detections else "visual-context-only"}
    finally:
        model_lock.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("service", choices=["yolo", "vlm"])
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    ROLE = args.service
    uvicorn.run(app, host="127.0.0.1", port=args.port or (8000 if ROLE == "yolo" else 8001))
