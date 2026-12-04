import dotenv from "dotenv";
import express from "express";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI, Type } from "@google/genai";

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const localConfig = JSON.parse(fs.readFileSync(path.join(__dirname, "local-config.json"), "utf8"));

function getGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      "GEMINI_API_KEY is not configured in environment secrets. Please set GEMINI_API_KEY in Settings > Secrets."
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

interface DetectionInput {
  id: number;
  label: string;
  confidence: number;
  bbox: { x: number; y: number; w: number; h: number };
  zone?: string;
}

function buildPaperPrompt(detections: DetectionInput[], customInstruction?: string): string {
  const detectionLines =
    detections.length > 0
      ? detections
          .map(
            (d) =>
              `[id=${d.id}, cls=${d.label}, conf=${d.confidence.toFixed(2)}, bbox=(${d.bbox.x.toFixed(
                2
              )},${d.bbox.y.toFixed(2)},${d.bbox.w.toFixed(2)},${d.bbox.h.toFixed(2)})]`
          )
          .join(";\n")
      : "[none detected by micro-level detector]";

  const instruction =
    customInstruction?.trim() ||
    "Explain ONLY what is listed in DETECTIONS above from the YOLO detector. Do not mention, count, or infer any person, object, or behavior that is not in DETECTIONS. Summarize the detected labels, counts, confidence scores, and spatial zone distribution, and estimate an engagement score in [0,1] strictly from those detections.";

  return `DETECTIONS:\n${detectionLines}\n\nINSTRUCTION:\n${instruction}`;
}

function validateRemoteUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Only http:// or https:// endpoint URLs are allowed.");
  }
  return parsed;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: "25mb" }));

  app.get("/api/local/config", (_req, res) => {
    const videoAvailable = Boolean(localConfig.testVideo) && fs.existsSync(path.resolve(__dirname, localConfig.testVideo));
    res.json({ videoUrl: videoAvailable ? "/api/local/video" : null,
      videoName: videoAvailable ? path.basename(localConfig.testVideo) : "Uploaded Video",
      vlmModel: localConfig.vlmModel, yoloEndpoint: `${localConfig.yoloUrl}/predict` });
  });
  app.get("/api/local/video", (_req, res) => {
    res.sendFile(path.resolve(__dirname, localConfig.testVideo));
  });
  app.get("/api/local/health", async (_req, res) => {
    const checks = await Promise.all([localConfig.yoloUrl, localConfig.vlmUrl].map(async (url: string) => {
      try {
        const response = await fetch(`${url}/health`, { signal: AbortSignal.timeout(3000) });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return await response.json();
      } catch (error) { return { ready: false, error: String(error) }; }
    }));
    const ready = checks.every((item) => item.ready);
    res.status(ready ? 200 : 503).json({ ready, yolo: checks[0], vlm: checks[1] });
  });

  // Health check
  app.get("/api/health", (_req, res) => {
    res.json({
      status: "ok",
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
      timestamp: new Date().toISOString(),
    });
  });

  // Check connectivity to an external user-hosted YOLO11 or VLM endpoint
  app.post("/api/endpoint/ping", async (req, res) => {
    try {
      const { url } = req.body as { url?: string };
      if (!url) {
        res.status(400).json({ ok: false, error: "Endpoint URL is required." });
        return;
      }
      const parsed = validateRemoteUrl(url);
      const started = performance.now();
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 5000);
      try {
        const response = await fetch(parsed.toString(), {
          method: "GET",
          signal: controller.signal,
        });
        const latencyMs = Math.round(performance.now() - started);
        res.json({
          ok: response.ok || response.status < 500,
          status: response.status,
          latencyMs,
        });
      } finally {
        clearTimeout(timeout);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "Failed to reach endpoint.";
      res.status(502).json({ ok: false, error: message });
    }
  });

  // Backend YOLO inference proxy (for custom fine-tuned Python YOLO11 servers)
  // OR immediate Server-Side Gemini Vision bbox detection test mode
  app.post("/api/yolo/infer", async (req, res) => {
    const started = performance.now();
    try {
      const {
        imageBase64,
        mimeType = "image/jpeg",
        confThreshold = localConfig.confidenceThreshold ?? 0.25,
        iouThreshold = 0.45,
        targetMode = "custom-http",
        customEndpointUrl = `${localConfig.yoloUrl}/predict`,
        targetClasses = ["hand-raising", "reading", "writing"],
      } = req.body as {
        imageBase64?: string;
        mimeType?: string;
        confThreshold?: number;
        iouThreshold?: number;
        targetMode?: "custom-http" | "server-gemini-vision";
        customEndpointUrl?: string;
        targetClasses?: string[];
      };

      if (!imageBase64) {
        res.status(400).json({ error: "imageBase64 is required." });
        return;
      }

      if (targetMode === "custom-http") {
        if (!customEndpointUrl) {
          res.status(400).json({ error: "customEndpointUrl is required for custom-http mode." });
          return;
        }
        const parsed = validateRemoteUrl(customEndpointUrl);
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 15000);
        try {
          const upstream = await fetch(parsed.toString(), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              image_base64: imageBase64,
              mime_type: mimeType,
              conf_threshold: confThreshold,
              iou_threshold: iouThreshold,
            }),
            signal: controller.signal,
          });

          if (!upstream.ok) {
            const errBody = await upstream.text();
            res.status(upstream.status).json({
              error: `Upstream YOLO server returned ${upstream.status}: ${errBody.slice(0, 300)}`,
            });
            return;
          }

          const payload = (await upstream.json()) as {
            detections?: Array<{
              id?: number;
              label?: string;
              class?: string;
              confidence?: number;
              score?: number;
              bbox?: [number, number, number, number] | { x: number; y: number; w: number; h: number };
            }>;
            inference_ms?: number;
            model_name?: string;
          };

          const rawList = Array.isArray(payload.detections) ? payload.detections : [];
          const normalized = rawList.map((det, idx) => {
            let x = 0,
              y = 0,
              w = 0,
              h = 0;
            if (Array.isArray(det.bbox) && det.bbox.length === 4) {
              [x, y, w, h] = det.bbox;
            } else if (det.bbox && !Array.isArray(det.bbox)) {
              x = det.bbox.x;
              y = det.bbox.y;
              w = det.bbox.w;
              h = det.bbox.h;
            }
            const cx = x + w / 2;
            const zone = cx < 0.33 ? "Left Lateral" : cx > 0.67 ? "Right Lateral" : "Central";
            return {
              id: det.id ?? idx + 1,
              label: det.label || det.class || "unknown",
              confidence: Number(det.confidence ?? det.score ?? 0),
              bbox: { x, y, w, h },
              zone,
            };
          });

          const latencyMs = Math.round(performance.now() - started);
          res.json({
            detections: normalized,
            inferenceMs: payload.inference_ms ?? latencyMs,
            roundTripMs: latencyMs,
            modelName: payload.model_name || "Custom YOLO11 Endpoint",
          });
          return;
        } finally {
          clearTimeout(timeout);
        }
      }

      // Server-side pretrained vision detection (useful for backend pipeline validation before Python YOLO is attached)
      const ai = getGeminiClient();
      const classesText = targetClasses.join(", ");
      const response = await ai.models.generateContent({
        model: "gemini-4-hydrogen",
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: imageBase64,
              },
            },
            {
              text: `Detect visible student classroom behaviors in this image. Target behavior classes: ${classesText}. Only include detections with confidence >= ${confThreshold}. Return normalized coordinates in [0, 1000] scale as ymin, xmin, ymax, xmax.`,
            },
          ],
        },
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              detections: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    label: { type: Type.STRING },
                    confidence: { type: Type.NUMBER },
                    ymin: { type: Type.NUMBER },
                    xmin: { type: Type.NUMBER },
                    ymax: { type: Type.NUMBER },
                    xmax: { type: Type.NUMBER },
                  },
                  required: ["label", "confidence", "ymin", "xmin", "ymax", "xmax"],
                },
              },
            },
            required: ["detections"],
          },
        },
      });

      const parsed = JSON.parse((response.text ?? '{"detections":[]}').trim()) as {
        detections: Array<{
          label: string;
          confidence: number;
          ymin: number;
          xmin: number;
          ymax: number;
          xmax: number;
        }>;
      };

      const detections = (parsed.detections || [])
        .filter((d) => d.confidence >= confThreshold)
        .map((d, idx) => {
          const x = Math.max(0, Math.min(1, d.xmin / 1000));
          const y = Math.max(0, Math.min(1, d.ymin / 1000));
          const w = Math.max(0.01, Math.min(1 - x, (d.xmax - d.xmin) / 1000));
          const h = Math.max(0.01, Math.min(1 - y, (d.ymax - d.ymin) / 1000));
          const cx = x + w / 2;
          const zone = cx < 0.33 ? "Left Lateral" : cx > 0.67 ? "Right Lateral" : "Central";
          return {
            id: idx + 1,
            label: d.label,
            confidence: d.confidence,
            bbox: { x, y, w, h },
            zone,
          };
        });

      const latencyMs = Math.round(performance.now() - started);
      res.json({
        detections,
        inferenceMs: latencyMs,
        roundTripMs: latencyMs,
        modelName: "gemini-4-hydrogen (Server Vision Fallback)",
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : "Backend inference failed.";
      res.status(500).json({ error: message });
    }
  });

  // Macro-level VLM Semantic Interpretation Endpoint (Paper Section III.B)
  app.post("/api/vlm/analyze", async (req, res) => {
    const started = performance.now();
    try {
      const {
        imageBase64,
        mimeType = "image/jpeg",
        detections = [],
        customInstruction,
        vlmConfig,
      } = req.body as {
        imageBase64?: string;
        mimeType?: string;
        detections?: DetectionInput[];
        customInstruction?: string;
        vlmConfig?: {
          provider?: "gemini" | "openai-compatible" | "local-backend";
          geminiModel?: "gemini-3.1-flash-lite" | "gemini-4-hydrogen";
          endpointUrl?: string;
          modelName?: string;
          bearerToken?: string;
        };
      };

      if (!imageBase64) {
        res.status(400).json({ error: "imageBase64 is required." });
        return;
      }

      const promptText = buildPaperPrompt(detections, customInstruction);

      if (!vlmConfig?.provider || vlmConfig.provider === "local-backend") {
        const upstream = await fetch(`${localConfig.vlmUrl}/analyze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_base64: imageBase64, detections,
            frame_id: req.body.frameId, video_time: req.body.videoTime,
            custom_instruction: customInstruction || "" }),
          signal: AbortSignal.timeout(30000),
        });
        const payload = await upstream.json();
        if (!upstream.ok) {
          res.status(upstream.status).json({ error: payload.detail || "Local VLM inference failed" });
          return;
        }
        res.json(payload);
        return;
      }

      // If YOLO detected nothing, do not let the VLM guess from the raw image
      if (!detections || detections.length === 0) {
        res.json({
          analysis: {
            engagementScore: 0,
            engagementLevel: "Low",
            narrativeSummary:
              "YOLO detected 0 objects above the confidence threshold in this frame, so there are no detected behaviors to explain.",
            behaviorDistributionSummary: "0 detections returned by YOLO.",
            spatialPatterns: [],
            actionableInsights: [
              "No detections were read by YOLO. Lower the confidence threshold or run detection on a frame with visible targets.",
            ],
          },
          promptText,
          modelUsed:
            vlmConfig?.provider === "openai-compatible"
              ? vlmConfig.modelName?.trim() || "Qwen/Qwen2.5-VL-7B-Instruct"
              : "gemini-4-hydrogen (YOLO-Grounded VLM)",
          latencyMs: Math.round(performance.now() - started),
        });
        return;
      }

      const strictYoloRule =
        "STRICT GROUNDING RULE: Explain ONLY the items explicitly listed in DETECTIONS from YOLO. Do NOT mention, count, or invent any student, object, or behavior that is outside DETECTIONS. Every count, class label, confidence reference, and spatial zone (Left Lateral x<0.33, Central 0.33-0.67, Right Lateral x>0.67) must come strictly from DETECTIONS.";

      // Custom OpenAI-compatible VLM endpoint (e.g. local Qwen2.5-VL-7B via vLLM / Ollama)
      if (vlmConfig?.provider === "openai-compatible") {
        if (!vlmConfig.endpointUrl) {
          res.status(400).json({ error: "Custom VLM endpointUrl is required." });
          return;
        }
        const parsedUrl = validateRemoteUrl(vlmConfig.endpointUrl);
        const targetModel = vlmConfig.modelName?.trim() || "Qwen/Qwen2.5-VL-7B-Instruct";

        const jsonInstruction = `${strictYoloRule}\n\n${promptText}\n\nRespond ONLY with valid JSON containing keys: engagementScore (number 0..1), engagementLevel ("High"|"Moderate"|"Low"), narrativeSummary (string), behaviorDistributionSummary (string), spatialPatterns (array of {zone, observation, activityLevel}), and actionableInsights (array of strings).`;

        const headers: Record<string, string> = {
          "Content-Type": "application/json",
        };
        if (vlmConfig.bearerToken?.trim()) {
          headers.Authorization = `Bearer ${vlmConfig.bearerToken.trim()}`;
        }

        const upstream = await fetch(parsedUrl.toString(), {
          method: "POST",
          headers,
          body: JSON.stringify({
            model: targetModel,
            messages: [
              {
                role: "user",
                content: [
                  {
                    type: "image_url",
                    image_url: { url: `data:${mimeType};base64,${imageBase64}` },
                  },
                  { type: "text", text: jsonInstruction },
                ],
              },
            ],
            temperature: 0.2,
          }),
        });

        if (!upstream.ok) {
          const errText = await upstream.text();
          res.status(upstream.status).json({
            error: `Custom VLM endpoint returned ${upstream.status}: ${errText.slice(0, 300)}`,
          });
          return;
        }

        const data = (await upstream.json()) as {
          choices?: Array<{ message?: { content?: string } }>;
        };
        const rawContent = data.choices?.[0]?.message?.content ?? "";
        const cleaned = rawContent
          .replace(/^```json\s*/i, "")
          .replace(/```$/i, "")
          .trim();

        let analysis;
        try {
          analysis = JSON.parse(cleaned);
        } catch {
          analysis = {
            engagementScore: 0.65,
            engagementLevel: "Moderate",
            narrativeSummary: rawContent || "Received unstructured response from custom VLM.",
            behaviorDistributionSummary: `${detections.length} micro-level detections passed to VLM.`,
            spatialPatterns: [],
            actionableInsights: [
              "Configure your Qwen2.5-VL prompt or JSON parser if structured fields are needed.",
            ],
          };
        }

        res.json({
          analysis,
          promptText,
          modelUsed: targetModel,
          latencyMs: Math.round(performance.now() - started),
        });
        return;
      }

      // Default: Pretrained Gemini Vision VLM via @google/genai
      const selectedGeminiModel =
        vlmConfig?.geminiModel === "gemini-4-hydrogen"
          ? "gemini-4-hydrogen"
          : "gemini-3.1-flash-lite";
      const ai = getGeminiClient();
      const response = await ai.models.generateContent({
        model: selectedGeminiModel,
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: imageBase64,
              },
            },
            {
              text: promptText,
            },
          ],
        },
        config: {
          systemInstruction:
            "You are a strict detection-grounded Vision-Language Model paired with a real-time YOLO detector. Your sole task is to explain ONLY what YOLO read in DETECTIONS. STRICT RULES: (1) NEVER mention, count, or infer any student, object, or behavior that is not explicitly present in DETECTIONS. (2) Describe only the detected classes, object IDs, confidence levels, and bounding-box spatial zones (Left Lateral x+w/2 < 0.33, Central 0.33-0.67, Right Lateral > 0.67) from DETECTIONS. (3) Use the image solely as visual confirmation for those exact bounding boxes—never report undetected items. (4) Compute engagementScore [0,1] and actionableInsights strictly from the YOLO detections provided.",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              engagementScore: {
                type: Type.NUMBER,
                description: "Overall classroom engagement score strictly between 0.0 and 1.0.",
              },
              engagementLevel: {
                type: Type.STRING,
                description: 'Must be one of: "High", "Moderate", or "Low".',
              },
              narrativeSummary: {
                type: Type.STRING,
                description:
                  "Concise 2-3 sentence educator-readable summary of classroom dynamics combining visual evidence and detected behaviors.",
              },
              behaviorDistributionSummary: {
                type: Type.STRING,
                description:
                  "Summary of detected behavior counts and dominant participation mode.",
              },
              spatialPatterns: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    zone: {
                      type: Type.STRING,
                      description: 'Classroom zone such as "Left Lateral", "Central Rows", "Right Lateral", or "Back Rows".',
                    },
                    observation: { type: Type.STRING },
                    activityLevel: {
                      type: Type.STRING,
                      description: 'One of "High", "Moderate", "Low".',
                    },
                  },
                  required: ["zone", "observation", "activityLevel"],
                },
              },
              actionableInsights: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: "2 to 4 concrete pedagogical recommendations for the teacher.",
              },
            },
            required: [
              "engagementScore",
              "engagementLevel",
              "narrativeSummary",
              "behaviorDistributionSummary",
              "spatialPatterns",
              "actionableInsights",
            ],
          },
        },
      });

      const rawText = (response.text ?? "{}").trim();
      const analysis = JSON.parse(rawText);
      const latencyMs = Math.round(performance.now() - started);

      res.json({
        analysis,
        promptText,
        modelUsed: `${selectedGeminiModel} (YOLO-Grounded VLM)`,
        latencyMs,
      });
    } catch (error: unknown) {
      const errObj = error as { status?: number; message?: string };
      let status = typeof errObj?.status === "number" ? errObj.status : 500;
      let message =
        errObj?.message || "Failed to execute VLM semantic analysis.";
      if (message.includes("429") || message.includes("RESOURCE_EXHAUSTED")) {
        status = 429;
        message =
          "Quota Gemini API Free Tier habis (429 RESOURCE_EXHAUSTED). Pindahkan VLM Provider di Model Adapter ke Local Browser VLM (SmolVLM-256M) yang bebas kuota, atau gunakan API key berbayar di Settings > Secrets.";
      } else if (message.includes("403") || message.includes("API_KEY_INVALID")) {
        status = 403;
        message =
          "GEMINI_API_KEY tidak valid atau belum disetel di Settings > Secrets.";
      }
      res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
    }
  });

  // Vite dev middleware or static production serving
  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, "dist");
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get("*", (_req, res) => {
        res.sendFile(path.join(distPath, "index.html"));
      });
    }
  }

  app.listen(PORT, "127.0.0.1", () => {
    console.log(`ClassSense Lab server listening on http://127.0.0.1:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
