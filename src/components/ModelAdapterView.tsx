import { CheckCircle2, Cpu, FileUp, Loader2, Server, Wifi } from "lucide-react";
import { useRef, useState, type ChangeEvent } from "react";
import type { DetectorConfig, VlmAutoSyncMode, VlmConfig } from "../types/inference";
import { PRETRAINED_DETECTOR_PRESETS } from "../utils/transformersDetector";

interface ModelAdapterViewProps {
  detectorConfig: DetectorConfig;
  onUpdateDetectorConfig: (next: Partial<DetectorConfig>) => void;
  vlmConfig: VlmConfig;
  onUpdateVlmConfig: (next: Partial<VlmConfig>) => void;
  onUploadOnnxFile: (file: File) => Promise<void>;
  onnxStatus: string | null;
}

export function ModelAdapterView({
  detectorConfig,
  onUpdateDetectorConfig,
  vlmConfig,
  onUpdateVlmConfig,
  onUploadOnnxFile,
  onnxStatus,
}: ModelAdapterViewProps) {
  const onnxInputRef = useRef<HTMLInputElement | null>(null);
  const [yoloPingResult, setYoloPingResult] = useState<string | null>(null);
  const [vlmPingResult, setVlmPingResult] = useState<string | null>(null);
  const [isPingingYolo, setIsPingingYolo] = useState(false);
  const [isPingingVlm, setIsPingingVlm] = useState(false);

  const handleOnnxFileSelect = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await onUploadOnnxFile(file);
    e.target.value = "";
  };

  const pingEndpoint = async (
    url: string,
    setBusy: (b: boolean) => void,
    setResult: (msg: string) => void
  ) => {
    if (!url.trim()) {
      setResult("Enter a valid http:// or https:// endpoint URL first.");
      return;
    }
    setBusy(true);
    setResult("");
    try {
      const res = await fetch("/api/endpoint/ping", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      const data = (await res.json()) as {
        ok?: boolean;
        status?: number;
        latencyMs?: number;
        error?: string;
      };
      if (data.ok) {
        setResult(`Connected (HTTP ${data.status}, ${data.latencyMs} ms)`);
      } else {
        setResult(`Failed: ${data.error || `HTTP ${data.status}`}`);
      }
    } catch (err) {
      setResult(err instanceof Error ? err.message : "Network ping error.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* Micro-Level YOLO Detector Adapter */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
        <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              01. Micro-Level YOLO Detector Adapter
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Start with pretrained browser YOLO now, then drop in your fine-tuned YOLO11 .onnx or Python FastAPI server later.
            </p>
          </div>
          <Cpu className="h-5 w-5 text-blue-600 shrink-0" />
        </div>

        {/* Mode selector */}
        <div className="space-y-2">
          <label className="block text-xs font-semibold text-slate-700">
            Detector Execution Backend
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <button
              type="button"
              onClick={() => onUpdateDetectorConfig({ mode: "transformers-yolo" })}
              className={`rounded-lg border p-3 text-left transition-colors ${
                detectorConfig.mode === "transformers-yolo"
                  ? "border-blue-600 bg-blue-50/50"
                  : "border-slate-200 hover:border-slate-300"
              }`}
            >
              <p className="text-xs font-semibold text-slate-900">Pretrained Browser</p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                WebGPU / WASM real-time
              </p>
            </button>

            <button
              type="button"
              onClick={() => onUpdateDetectorConfig({ mode: "custom-onnx" })}
              className={`rounded-lg border p-3 text-left transition-colors ${
                detectorConfig.mode === "custom-onnx"
                  ? "border-blue-600 bg-blue-50/50"
                  : "border-slate-200 hover:border-slate-300"
              }`}
            >
              <p className="text-xs font-semibold text-slate-900">Custom .ONNX</p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Load fine-tuned YOLO11
              </p>
            </button>

            <button
              type="button"
              onClick={() => onUpdateDetectorConfig({ mode: "backend-api" })}
              className={`rounded-lg border p-3 text-left transition-colors ${
                detectorConfig.mode === "backend-api"
                  ? "border-blue-600 bg-blue-50/50"
                  : "border-slate-200 hover:border-slate-300"
              }`}
            >
              <p className="text-xs font-semibold text-slate-900">Backend API</p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Python / Server proxy
              </p>
            </button>
          </div>
        </div>

        {/* Mode 1: Pretrained Browser */}
        {detectorConfig.mode === "transformers-yolo" && (
          <div className="space-y-4">
            <div className="space-y-2">
              <label className="block text-xs font-medium text-slate-700">
                Pretrained Model Checkpoint
              </label>
              <div className="space-y-2">
                {PRETRAINED_DETECTOR_PRESETS.map((preset) => {
                  const selected = detectorConfig.transformersModelId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() =>
                        onUpdateDetectorConfig({ transformersModelId: preset.id })
                      }
                      className={`w-full rounded-lg border p-3 text-left transition-colors ${
                        selected
                          ? "border-blue-600 bg-blue-50/40"
                          : "border-slate-200 hover:border-slate-300"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-900">
                          {preset.label}
                        </span>
                        <span className="font-mono text-[11px] text-slate-500">
                          {preset.architecture}
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-600">
                        {preset.description}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            <label className="flex items-start gap-2.5 rounded-lg border border-slate-200 bg-slate-50 p-3 cursor-pointer">
              <input
                type="checkbox"
                checked={detectorConfig.mapCocoToClassroom}
                onChange={(e) =>
                  onUpdateDetectorConfig({ mapCocoToClassroom: e.target.checked })
                }
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-blue-600"
              />
              <div className="text-xs">
                <p className="font-medium text-slate-800">
                  Map COCO classes to classroom context
                </p>
                <p className="text-slate-500">
                  Preview labels as student (person), reading-material (book), desk-work (laptop) before SCB2 fine-tuning.
                </p>
              </div>
            </label>
          </div>
        )}

        {/* Mode 2: Custom Fine-Tuned .ONNX */}
        {detectorConfig.mode === "custom-onnx" && (
          <div className="space-y-4">
            <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-4 text-center">
              <FileUp className="mx-auto h-6 w-6 text-slate-400" />
              <p className="mt-2 text-xs font-semibold text-slate-800">
                {detectorConfig.customOnnxFileName || "Upload Exported YOLO11 .onnx Weights"}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                Supports Ultralytics YOLO11 / YOLOv8 [1, 4+C, 8400] and YOLOv10 [1, N, 6] tensors directly in browser.
              </p>
              <button
                type="button"
                onClick={() => onnxInputRef.current?.click()}
                className="mt-3 rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 transition-colors"
              >
                Select .onnx File
              </button>
              <input
                ref={onnxInputRef}
                type="file"
                accept=".onnx"
                onChange={handleOnnxFileSelect}
                className="hidden"
              />
              {onnxStatus && (
                <p className="mt-2 text-[11px] font-mono text-teal-700">{onnxStatus}</p>
              )}
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Class Labels (comma-separated, index order)
              </label>
              <input
                type="text"
                value={detectorConfig.customOnnxClassNames}
                onChange={(e) =>
                  onUpdateDetectorConfig({ customOnnxClassNames: e.target.value })
                }
                placeholder="hand-raising, reading, writing"
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
              />
              <p className="mt-1 text-[11px] text-slate-500">
                Default matches SCB2 3-class labels from Zhu et al. (2026). Leave empty to fall back to 80 COCO classes.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Input Resolution
                </label>
                <select
                  value={detectorConfig.customOnnxInputSize}
                  onChange={(e) =>
                    onUpdateDetectorConfig({
                      customOnnxInputSize: Number(e.target.value),
                    })
                  }
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs text-slate-800"
                >
                  <option value={640}>640 x 640</option>
                  <option value={512}>512 x 512</option>
                  <option value={416}>416 x 416</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  IoU NMS Threshold
                </label>
                <input
                  type="number"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  value={detectorConfig.iouThreshold}
                  onChange={(e) =>
                    onUpdateDetectorConfig({ iouThreshold: Number(e.target.value) })
                  }
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs text-slate-800"
                />
              </div>
            </div>
          </div>
        )}

        {/* Mode 3: Backend API Proxy */}
        {detectorConfig.mode === "backend-api" && (
          <div className="space-y-4">
            <div className="space-y-2">
              <label className="block text-xs font-medium text-slate-700">
                Backend Routing Mode (POST /api/yolo/infer)
              </label>
              <div className="grid grid-cols-1 gap-2">
                <label className="flex items-start gap-2.5 rounded-lg border border-slate-200 p-3 cursor-pointer">
                  <input
                    type="radio"
                    name="backendYoloMode"
                    checked={detectorConfig.backendYoloMode === "server-gemini-vision"}
                    onChange={() =>
                      onUpdateDetectorConfig({ backendYoloMode: "server-gemini-vision" })
                    }
                    className="mt-0.5"
                  />
                  <div className="text-xs">
                    <p className="font-semibold text-slate-900">
                      Built-in Server Vision Detector (Ready Now)
                    </p>
                    <p className="text-slate-500">
                      Detects hand-raising, reading, and writing on still frames via Express backend before Python YOLO is deployed.
                    </p>
                  </div>
                </label>

                <label className="flex items-start gap-2.5 rounded-lg border border-slate-200 p-3 cursor-pointer">
                  <input
                    type="radio"
                    name="backendYoloMode"
                    checked={detectorConfig.backendYoloMode === "custom-http"}
                    onChange={() =>
                      onUpdateDetectorConfig({ backendYoloMode: "custom-http" })
                    }
                    className="mt-0.5"
                  />
                  <div className="text-xs">
                    <p className="font-semibold text-slate-900">
                      External Fine-Tuned Python YOLO11 Service
                    </p>
                    <p className="text-slate-500">
                      Express proxies frames to your Ultralytics / Transformer-Enhanced YOLO11 FastAPI endpoint.
                    </p>
                  </div>
                </label>
              </div>
            </div>

            {detectorConfig.backendYoloMode === "custom-http" && (
              <div className="space-y-2">
                <label className="block text-xs font-medium text-slate-700">
                  Python YOLO11 Inference Endpoint URL
                </label>
                <div className="flex gap-2">
                  <input
                    type="url"
                    value={detectorConfig.customBackendYoloUrl}
                    onChange={(e) =>
                      onUpdateDetectorConfig({ customBackendYoloUrl: e.target.value })
                    }
                    placeholder="http://127.0.0.1:8000/predict"
                    className="flex-1 rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() =>
                      pingEndpoint(
                        detectorConfig.customBackendYoloUrl,
                        setIsPingingYolo,
                        setYoloPingResult
                      )
                    }
                    disabled={isPingingYolo}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
                  >
                    {isPingingYolo ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Wifi className="h-3.5 w-3.5" />
                    )}
                    <span>Test</span>
                  </button>
                </div>
                {yoloPingResult && (
                  <p className="text-[11px] font-mono text-slate-600">{yoloPingResult}</p>
                )}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Macro-Level VLM Adapter */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
        <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              02. Macro-Level VLM Adapter
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Interpret video frames with the local GPU VLM or configure another provider.
            </p>
          </div>
          <Server className="h-5 w-5 text-teal-600 shrink-0" />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          <button type="button" onClick={() => onUpdateVlmConfig({ provider: "local-backend" })}
            className={`rounded-lg border p-3 text-left ${vlmConfig.provider === "local-backend" ? "border-blue-600 bg-blue-50/50" : "border-slate-200"}`}>
            <p className="text-xs font-semibold">Local GPU VLM</p>
            <p className="text-[11px] text-slate-500">SmolVLM-256M · Python backend</p>
          </button>
          <button
            type="button"
            onClick={() => onUpdateVlmConfig({ provider: "gemini" })}
            className={`rounded-lg border p-3 text-left transition-colors ${
              vlmConfig.provider === "gemini"
                ? "border-blue-600 bg-blue-50/50"
                : "border-slate-200 hover:border-slate-300"
            }`}
          >
            <div className="flex items-center justify-between">
              <p className="text-xs font-semibold text-slate-900">Cloud Gemini VLM</p>
              <CheckCircle2 className="h-3.5 w-3.5 text-teal-600" />
            </div>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {vlmConfig.geminiModel} via backend
            </p>
          </button>

          <button
            type="button"
            onClick={() => onUpdateVlmConfig({ provider: "browser-smolvlm" })}
            className={`rounded-lg border p-3 text-left transition-colors ${
              vlmConfig.provider === "browser-smolvlm"
                ? "border-blue-600 bg-blue-50/50"
                : "border-slate-200 hover:border-slate-300"
            }`}
          >
            <p className="text-xs font-semibold text-slate-900">
              Local Browser VLM
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              SmolVLM-256M · Zero API quota
            </p>
          </button>

          <button
            type="button"
            onClick={() => onUpdateVlmConfig({ provider: "openai-compatible" })}
            className={`rounded-lg border p-3 text-left transition-colors ${
              vlmConfig.provider === "openai-compatible"
                ? "border-blue-600 bg-blue-50/50"
                : "border-slate-200 hover:border-slate-300"
            }`}
          >
            <p className="text-xs font-semibold text-slate-900">
              Custom Qwen2.5-VL
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              OpenAI-compatible endpoint
            </p>
          </button>
        </div>

        {vlmConfig.provider === "local-backend" ? (
          <p className="rounded-lg bg-slate-50 p-4 text-xs text-slate-600">
            SmolVLM runs locally alongside your trained YOLO model. Video detection continues while VLM analyzes a sampled frame.
          </p>
        ) : vlmConfig.provider === "gemini" ? (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600 space-y-3">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Gemini VLM Model
              </label>
              <select
                value={vlmConfig.geminiModel}
                onChange={(e) =>
                  onUpdateVlmConfig({
                    geminiModel: e.target.value as VlmConfig["geminiModel"],
                  })
                }
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 font-mono text-xs text-slate-800"
              >
                <option value="gemini-3.1-flash-lite">gemini-3.1-flash-lite (Fast / Lightweight)</option>
                <option value="gemini-4-hydrogen">gemini-4-hydrogen (Gemini 4 Flash)</option>
              </select>
            </div>
            <p className="leading-relaxed">
              Runs server-side through Express with strict YOLO-detection-only grounding. Note: Free-tier Gemini API keys have low daily request quotas during continuous webcam loops.
            </p>
          </div>
        ) : vlmConfig.provider === "browser-smolvlm" ? (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600 space-y-2">
            <p className="font-semibold text-slate-900">
              Local Pretrained VLM: HuggingFaceTB/SmolVLM-256M-Instruct
            </p>
            <p className="leading-relaxed">
              Runs directly in your browser via WebGPU/WASM using @huggingface/transformers. First run downloads quantized weights (~200MB) and caches them locally with zero API quota limits for real-time webcam testing.
            </p>
          </div>
        ) : (
          <div className="space-y-3.5">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                OpenAI-Compatible Chat Completions URL
              </label>
              <div className="flex gap-2">
                <input
                  type="url"
                  value={vlmConfig.customEndpointUrl}
                  onChange={(e) =>
                    onUpdateVlmConfig({ customEndpointUrl: e.target.value })
                  }
                  placeholder="http://127.0.0.1:8001/v1/chat/completions"
                  className="flex-1 rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() =>
                    pingEndpoint(
                      vlmConfig.customEndpointUrl,
                      setIsPingingVlm,
                      setVlmPingResult
                    )
                  }
                  disabled={isPingingVlm}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
                >
                  {isPingingVlm ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Wifi className="h-3.5 w-3.5" />
                  )}
                  <span>Test</span>
                </button>
              </div>
              {vlmPingResult && (
                <p className="mt-1 text-[11px] font-mono text-slate-600">
                  {vlmPingResult}
                </p>
              )}
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Model Identifier
              </label>
              <input
                type="text"
                value={vlmConfig.customModelName}
                onChange={(e) =>
                  onUpdateVlmConfig({ customModelName: e.target.value })
                }
                placeholder="Qwen/Qwen2.5-VL-7B-Instruct"
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Optional Bearer Token (Local vLLM / Ollama)
              </label>
              <input
                type="password"
                value={vlmConfig.customBearerToken}
                onChange={(e) =>
                  onUpdateVlmConfig({ customBearerToken: e.target.value })
                }
                placeholder="Leave blank if local server requires no token"
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
              />
            </div>
          </div>
        )}

        <div className="border-t border-slate-100 pt-4">
          <label className="block text-xs font-medium text-slate-700 mb-1.5">
            Real-Time VLM Sync Mode
          </label>
          <select
            value={vlmConfig.autoSyncMode}
            onChange={(e) =>
              onUpdateVlmConfig({ autoSyncMode: e.target.value as VlmAutoSyncMode })
            }
            className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
          >
            <option value="on-change">
              Realtime: latest YOLO frame, including unchanged / empty detections (~1s)
            </option>
            <option value="interval-5">Fixed interval every 5 seconds during live loop</option>
            <option value="interval-10">Fixed interval every 10 seconds during live loop</option>
            <option value="manual">Manual trigger only</option>
          </select>
        </div>
      </section>
    </div>
  );
}
