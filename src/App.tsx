import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnalysisPanel } from "./components/AnalysisPanel";
import { InferenceCanvas } from "./components/InferenceCanvas";
import { ModelAdapterView } from "./components/ModelAdapterView";
import { PaperReferenceView } from "./components/PaperReferenceView";
import { PromptInspectorView } from "./components/PromptInspectorView";
import { TopBar, type AppTab } from "./components/TopBar";
import { SAMPLE_SCENES } from "./data/sampleScenes";
import type {
  Detection,
  DetectorConfig,
  InferenceRunLog,
  InputSourceMode,
  VlmAnalysis,
  VlmConfig,
} from "./types/inference";
import {
  buildDetectionGuidedPrompt,
  DEFAULT_VLM_INSTRUCTION,
} from "./utils/promptBuilder";
import {
  PRETRAINED_DETECTOR_PRESETS,
  runTransformersInference,
} from "./utils/transformersDetector";
import { runLocalSmolVlmAnalysis } from "./utils/localVlm";
import {
  loadCustomOnnxModel,
  runOnnxYoloInference,
  type OnnxSessionHandle,
} from "./utils/yoloOnnx";

function cloneCanvas(source: HTMLCanvasElement): HTMLCanvasElement {
  const copy = document.createElement("canvas");
  copy.width = source.width;
  copy.height = source.height;
  const ctx = copy.getContext("2d");
  if (ctx) {
    ctx.drawImage(source, 0, 0);
  }
  return copy;
}

function canvasToBase64(canvas: HTMLCanvasElement, maxWidth = 1024): string {
  let targetCanvas = canvas;
  if (canvas.width > maxWidth) {
    const scale = maxWidth / canvas.width;
    const resized = document.createElement("canvas");
    resized.width = maxWidth;
    resized.height = Math.round(canvas.height * scale);
    const ctx = resized.getContext("2d");
    if (ctx) {
      ctx.drawImage(canvas, 0, 0, resized.width, resized.height);
      targetCanvas = resized;
    }
  }
  const dataUrl = targetCanvas.toDataURL("image/jpeg", 0.85);
  return dataUrl.split(",")[1] || "";
}

interface DetectedFrame {
  detections: Detection[];
  canvas: HTMLCanvasElement;
  label: string;
  frameId: number;
  videoTime?: number;
  yoloMs: number;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("inference");
  const [sourceMode, setSourceMode] = useState<InputSourceMode>("video");
  const [selectedSampleId, setSelectedSampleId] = useState<string>(SAMPLE_SCENES[0].id);

  const [detectorConfig, setDetectorConfig] = useState<DetectorConfig>({
    mode: "backend-api",
    transformersModelId: "Xenova/yolos-tiny",
    confThreshold: 0.25,
    iouThreshold: 0.45,
    mapCocoToClassroom: false,
    customOnnxFileName: null,
    customOnnxClassNames: "Using_phone, bend, bow_head, hand-raising, reading, sleep, turn_head, upright, writing",
    customOnnxInputSize: 640,
    backendYoloMode: "custom-http",
    customBackendYoloUrl: "http://127.0.0.1:8000/predict",
  });

  const [vlmConfig, setVlmConfig] = useState<VlmConfig>({
    provider: "local-backend",
    geminiModel: "gemini-3.1-flash-lite",
    customEndpointUrl: "http://127.0.0.1:8001/v1/chat/completions",
    customModelName: "Qwen/Qwen2.5-VL-7B-Instruct",
    customBearerToken: "",
    customInstruction: DEFAULT_VLM_INSTRUCTION,
    autoSyncMode: "on-change",
  });

  const [detections, setDetections] = useState<Detection[]>([]);
  const [yoloLatencyMs, setYoloLatencyMs] = useState<number | null>(null);
  const [streamFps, setStreamFps] = useState<number | null>(null);
  const [vlmLatencyMs, setVlmLatencyMs] = useState<number | null>(null);
  const [vlmFrame, setVlmFrame] = useState<{ id: number; videoTime?: number; detections: number } | null>(null);
  const [vlmAnalysis, setVlmAnalysis] = useState<VlmAnalysis | null>(null);
  const [yoloError, setYoloError] = useState<string | null>(null);
  const [vlmError, setVlmError] = useState<string | null>(null);

  const [isDetecting, setIsDetecting] = useState(false);
  const [isVlmRunning, setIsVlmRunning] = useState(false);
  const [isContinuous, setIsContinuous] = useState(false);
  const [showZoneGrid, setShowZoneGrid] = useState(true);
  const [showObjectIds, setShowObjectIds] = useState(true);
  const [modelLoadProgress, setModelLoadProgress] = useState<string | null>(null);
  const [onnxStatus, setOnnxStatus] = useState<string | null>(null);
  const [runLogs, setRunLogs] = useState<InferenceRunLog[]>([]);

  const onnxSessionRef = useRef<OnnxSessionHandle | null>(null);
  const detectInFlightRef = useRef(false);
  const vlmInFlightRef = useRef(false);
  const lastFrameTimeRef = useRef<number | null>(null);
  const lastVlmTimeRef = useRef<number>(0);
  const lastVlmFrameRef = useRef<number | null>(null);
  const frameSequenceRef = useRef(0);
  const pendingTimerRef = useRef<number | null>(null);
  const pendingVlmRef = useRef<DetectedFrame | null>(null);
  const latestDetectedFrameRef = useRef<DetectedFrame | null>(null);
  const sourceEpochRef = useRef(0);
  const continuousRef = useRef(isContinuous);
  continuousRef.current = isContinuous;

  useEffect(() => {
    lastFrameTimeRef.current = null;
    if (!isContinuous) {
      pendingVlmRef.current = null;
      if (pendingTimerRef.current !== null) window.clearTimeout(pendingTimerRef.current);
      pendingTimerRef.current = null;
    }
  }, [isContinuous]);

  useEffect(() => {
    sourceEpochRef.current += 1;
    pendingVlmRef.current = null;
    lastVlmFrameRef.current = null;
    setVlmAnalysis(null);
    setVlmFrame(null);
    if (pendingTimerRef.current !== null) window.clearTimeout(pendingTimerRef.current);
    pendingTimerRef.current = null;
    return () => {
      sourceEpochRef.current += 1;
      pendingVlmRef.current = null;
      if (pendingTimerRef.current !== null) window.clearTimeout(pendingTimerRef.current);
      pendingTimerRef.current = null;
    };
  }, [detectorConfig, vlmConfig]);

  const activeDetectorName = useMemo(() => {
    if (detectorConfig.mode === "transformers-yolo") {
      const preset = PRETRAINED_DETECTOR_PRESETS.find(
        (p) => p.id === detectorConfig.transformersModelId
      );
      return preset ? preset.label : detectorConfig.transformersModelId;
    }
    if (detectorConfig.mode === "custom-onnx") {
      return detectorConfig.customOnnxFileName
        ? `ONNX (${detectorConfig.customOnnxFileName})`
        : "Custom .ONNX (No file loaded)";
    }
    return detectorConfig.backendYoloMode === "custom-http"
      ? `Backend Proxy (${detectorConfig.customBackendYoloUrl})`
      : "Backend Server Vision (gemini-4-hydrogen)";
  }, [detectorConfig]);

  const activeVlmName = useMemo(() => {
    if (vlmConfig.provider === "local-backend") return "SmolVLM-256M (Local GPU Backend)";
    if (vlmConfig.provider === "browser-smolvlm") {
      return "SmolVLM-256M (Local Browser VLM)";
    }
    return vlmConfig.provider === "gemini"
      ? `${vlmConfig.geminiModel} (Cloud VLM)`
      : vlmConfig.customModelName || "Custom OpenAI-Compatible VLM";
  }, [vlmConfig]);

  const handleUploadOnnxFile = useCallback(async (file: File) => {
    setOnnxStatus(`Loading ${file.name}...`);
    setYoloError(null);
    try {
      const buffer = await file.arrayBuffer();
      const handle = await loadCustomOnnxModel(buffer, file.name);
      onnxSessionRef.current = handle;
      setDetectorConfig((prev) => ({
        ...prev,
        mode: "custom-onnx",
        customOnnxFileName: file.name,
      }));
      setOnnxStatus(`Ready: ${file.name} (input=${handle.inputName}, output=${handle.outputName})`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to parse ONNX model.";
      setOnnxStatus(`Error: ${msg}`);
      setYoloError(msg);
    }
  }, []);

  const executeVlmWithPayload = useCallback(
    async (
      payload: DetectedFrame,
      providerOverride?: VlmConfig["provider"]
    ) => {
      if (vlmInFlightRef.current) {
        pendingVlmRef.current = payload;
        return;
      }

      const activeProvider = providerOverride ?? vlmConfig.provider;
      const cooldownMs = activeProvider === "gemini" ? 3000 : 1000;

      vlmInFlightRef.current = true;
      const epoch = sourceEpochRef.current;
      setIsVlmRunning(true);
      setVlmError(null);
      lastVlmTimeRef.current = performance.now();
      let hitQuotaOrAuthError = false;

      try {
        let analysis: VlmAnalysis;
        let promptText: string;
        let modelUsed: string;
        let latencyMs: number;

        if (activeProvider === "browser-smolvlm") {
          const localRes = await runLocalSmolVlmAnalysis(
            payload.canvas,
            payload.detections,
            vlmConfig.customInstruction,
            (msg) => setModelLoadProgress(msg || null)
          );
          setModelLoadProgress(null);
          analysis = localRes.analysis;
          promptText = localRes.promptText;
          modelUsed = localRes.modelUsed;
          latencyMs = localRes.latencyMs;
        } else {
          const imageBase64 = canvasToBase64(payload.canvas, 1024);
          const res = await fetch("/api/vlm/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              imageBase64,
              mimeType: "image/jpeg",
              detections: payload.detections,
              frameId: payload.frameId,
              videoTime: payload.videoTime,
              customInstruction: vlmConfig.customInstruction,
              vlmConfig: {
                provider: activeProvider,
                geminiModel: vlmConfig.geminiModel,
                endpointUrl: vlmConfig.customEndpointUrl,
                modelName: vlmConfig.customModelName,
                bearerToken: vlmConfig.customBearerToken,
              },
            }),
          });

          const data = (await res.json()) as {
            analysis?: VlmAnalysis;
            promptText?: string;
            modelUsed?: string;
            latencyMs?: number;
            error?: string;
          };

          if (!res.ok || !data.analysis) {
            if (res.status === 429 || res.status === 403) {
              hitQuotaOrAuthError = true;
            }
            throw new Error(data.error || `VLM server error (HTTP ${res.status})`);
          }

          analysis = data.analysis;
          promptText =
            data.promptText ||
            buildDetectionGuidedPrompt(payload.detections, vlmConfig.customInstruction);
          modelUsed = data.modelUsed || activeVlmName;
          latencyMs = data.latencyMs ?? 0;
        }

        if (epoch !== sourceEpochRef.current) return;
        lastVlmFrameRef.current = payload.frameId;
        setVlmAnalysis(analysis);
        setVlmLatencyMs(latencyMs);
        setVlmFrame({ id: payload.frameId, videoTime: payload.videoTime, detections: payload.detections.length });

        setRunLogs((prev) => [
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            timestamp: new Date().toLocaleTimeString(),
            sourceLabel: payload.label,
            detectorName: activeDetectorName,
            vlmName: modelUsed,
            detectionCount: payload.detections.length,
            yoloLatencyMs: payload.yoloMs,
            vlmLatencyMs: latencyMs,
            engagementScore: analysis.engagementScore,
            promptText,
            analysis,
          },
          ...prev.slice(0, 49),
        ]);
      } catch (err) {
        setModelLoadProgress(null);
        if (epoch === sourceEpochRef.current) setVlmError(err instanceof Error ? err.message : "VLM analysis failed.");
        if (hitQuotaOrAuthError) {
          pendingVlmRef.current = null;
          if (pendingTimerRef.current !== null) {
            window.clearTimeout(pendingTimerRef.current);
            pendingTimerRef.current = null;
          }
        }
      } finally {
        vlmInFlightRef.current = false;
        setIsVlmRunning(false);

        const queued = pendingVlmRef.current;
        if (epoch === sourceEpochRef.current && continuousRef.current && !hitQuotaOrAuthError && queued && queued.frameId !== lastVlmFrameRef.current) {
          const elapsed = performance.now() - lastVlmTimeRef.current;
          const waitMs = Math.max(0, cooldownMs - elapsed);
          if (pendingTimerRef.current !== null) {
            window.clearTimeout(pendingTimerRef.current);
          }
          pendingTimerRef.current = window.setTimeout(() => {
            pendingTimerRef.current = null;
            const latest = pendingVlmRef.current;
            pendingVlmRef.current = null;
            if (continuousRef.current && latest && epoch === sourceEpochRef.current) {
              void executeVlmWithPayload(latest);
            }
          }, waitMs);
        } else {
          pendingVlmRef.current = null;
        }
      }
    },
    [activeDetectorName, activeVlmName, vlmConfig]
  );

  const handleRunVlm = useCallback(
    async (providerOverride?: VlmConfig["provider"]) => {
      const payload = latestDetectedFrameRef.current;
      if (!payload) {
        setVlmError("Run YOLO on a frame before VLM analysis.");
        return;
      }
      await executeVlmWithPayload(payload, providerOverride);
    },
    [executeVlmWithPayload]
  );

  const handleDetectFrame = useCallback(
    async (canvas: HTMLCanvasElement, sourceLabel: string, videoTime?: number) => {
      if (detectInFlightRef.current) return;
      detectInFlightRef.current = true;
      const epoch = sourceEpochRef.current;
      canvas = cloneCanvas(canvas);
      setIsDetecting(true);
      setYoloError(null);

      try {
        let nextDetections: Detection[] = [];
        let latency = 0;

        if (detectorConfig.mode === "transformers-yolo") {
          const result = await runTransformersInference(
            detectorConfig.transformersModelId,
            canvas,
            {
              confThreshold: detectorConfig.confThreshold,
              mapCocoToClassroom: detectorConfig.mapCocoToClassroom,
              onProgress: (info) => {
                if (info.status === "progress" && typeof info.progress === "number") {
                  setModelLoadProgress(
                    `Loading ${detectorConfig.transformersModelId} (${info.file ?? "weights"}): ${Math.round(
                      info.progress
                    )}%`
                  );
                } else if (info.status === "ready") {
                  setModelLoadProgress(null);
                }
              },
            }
          );
          setModelLoadProgress(null);
          nextDetections = result.detections;
          latency = result.inferenceMs;
        } else if (detectorConfig.mode === "custom-onnx") {
          if (!onnxSessionRef.current) {
            throw new Error(
              "No .onnx model loaded yet. Upload your YOLO11 .onnx file in Model Adapter."
            );
          }
          const classNames = detectorConfig.customOnnxClassNames
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
          const result = await runOnnxYoloInference(onnxSessionRef.current, canvas, {
            inputSize: detectorConfig.customOnnxInputSize,
            confThreshold: detectorConfig.confThreshold,
            iouThreshold: detectorConfig.iouThreshold,
            classNames,
          });
          nextDetections = result.detections;
          latency = result.inferenceMs;
        } else {
          // Backend API proxy (/api/yolo/infer)
          const imageBase64 = canvasToBase64(canvas, 960);
          const res = await fetch("/api/yolo/infer", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              imageBase64,
              mimeType: "image/jpeg",
              confThreshold: detectorConfig.confThreshold,
              iouThreshold: detectorConfig.iouThreshold,
              targetMode: detectorConfig.backendYoloMode,
              customEndpointUrl: detectorConfig.customBackendYoloUrl,
              targetClasses: detectorConfig.customOnnxClassNames
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean),
            }),
          });
          const data = (await res.json()) as {
            detections?: Detection[];
            inferenceMs?: number;
            error?: string;
          };
          if (!res.ok) {
            throw new Error(data.error || `Backend detector HTTP ${res.status}`);
          }
          nextDetections = data.detections || [];
          latency = data.inferenceMs ?? 0;
        }

        if (epoch !== sourceEpochRef.current) return;
        const detectedFrame: DetectedFrame = { detections: nextDetections, canvas,
          label: sourceLabel, frameId: ++frameSequenceRef.current, videoTime, yoloMs: latency };
        latestDetectedFrameRef.current = detectedFrame;
        const now = performance.now();
        if (lastFrameTimeRef.current !== null && isContinuous) {
          const dt = now - lastFrameTimeRef.current;
          if (dt > 0) {
            setStreamFps(Math.min(60, 1000 / dt));
          }
        } else if (!isContinuous) {
          setStreamFps(latency > 0 ? Math.min(60, 1000 / latency) : null);
        }
        lastFrameTimeRef.current = now;

        setDetections(nextDetections);
        setYoloLatencyMs(latency);

        if (!isContinuous) {
          const promptText = buildDetectionGuidedPrompt(
            nextDetections,
            vlmConfig.customInstruction
          );
          setRunLogs((prev) => [
            {
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              timestamp: new Date().toLocaleTimeString(),
              sourceLabel,
              detectorName: activeDetectorName,
              vlmName: "—",
              detectionCount: nextDetections.length,
              yoloLatencyMs: latency,
              vlmLatencyMs: null,
              engagementScore: null,
              promptText,
              analysis: null,
            },
            ...prev.slice(0, 49),
          ]);
        }

        // Keep exactly one latest YOLO frame, even when labels/counts stay unchanged or empty.
        if (vlmConfig.autoSyncMode === "on-change") {
          pendingVlmRef.current = detectedFrame;
          if (!vlmInFlightRef.current && pendingTimerRef.current === null) {
            const cooldownMs = vlmConfig.provider === "gemini" ? 3000 : 1000;
            const waitMs = isContinuous ? Math.max(0, cooldownMs - (now - lastVlmTimeRef.current)) : 0;
            pendingTimerRef.current = window.setTimeout(() => {
              pendingTimerRef.current = null;
              const latest = pendingVlmRef.current;
              pendingVlmRef.current = null;
              if (latest && epoch === sourceEpochRef.current) void executeVlmWithPayload(latest);
            }, waitMs);
          }
        }
      } catch (err) {
        setModelLoadProgress(null);
        setYoloError(err instanceof Error ? err.message : "YOLO detection failed.");
        if (isContinuous) {
          setIsContinuous(false);
        }
      } finally {
        detectInFlightRef.current = false;
        setIsDetecting(false);
      }
    },
    [
      detectorConfig,
      isContinuous,
      activeDetectorName,
      vlmConfig.customInstruction,
      vlmConfig.autoSyncMode,
      vlmConfig.provider,
      executeVlmWithPayload,
    ]
  );

  // Periodic VLM analysis during continuous webcam/video loop when fixed interval is chosen
  useEffect(() => {
    if (!isContinuous) return;
    if (vlmConfig.autoSyncMode !== "interval-5" && vlmConfig.autoSyncMode !== "interval-10") {
      return;
    }
    const intervalSec = vlmConfig.autoSyncMode === "interval-5" ? 5 : 10;
    const intervalId = window.setInterval(() => {
      void handleRunVlm();
    }, intervalSec * 1000);
    return () => window.clearInterval(intervalId);
  }, [isContinuous, vlmConfig.autoSyncMode, handleRunVlm]);

  const handleChangeSourceMode = (mode: InputSourceMode) => {
    sourceEpochRef.current += 1;
    latestDetectedFrameRef.current = null;
    setIsContinuous(false);
    setDetections([]);
    setVlmAnalysis(null);
    lastVlmFrameRef.current = null;
    setVlmFrame(null);
    pendingVlmRef.current = null;
    if (pendingTimerRef.current !== null) {
      window.clearTimeout(pendingTimerRef.current);
      pendingTimerRef.current = null;
    }
    setYoloError(null);
    setVlmError(null);
    setSourceMode(mode);
  };

  const handleSelectSample = (sampleId: string) => {
    sourceEpochRef.current += 1;
    latestDetectedFrameRef.current = null;
    setIsContinuous(false);
    setVlmAnalysis(null);
    lastVlmFrameRef.current = null;
    setVlmFrame(null);
    pendingVlmRef.current = null;
    if (pendingTimerRef.current !== null) {
      window.clearTimeout(pendingTimerRef.current);
      pendingTimerRef.current = null;
    }
    setYoloError(null);
    setVlmError(null);
    setSelectedSampleId(sampleId);
  };

  const handleSwitchToLocalVlm = useCallback(() => {
    setVlmConfig((prev) => ({ ...prev, provider: "browser-smolvlm" }));
    setVlmError(null);
    void handleRunVlm("browser-smolvlm");
  }, [handleRunVlm]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onRunVlm={() => void handleRunVlm()}
        isVlmRunning={isVlmRunning}
        canRunVlm={true}
      />

      {/* Contextual Workspace Sub-header */}
      <div className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-6 py-2.5 text-xs text-slate-500">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-slate-800">
              {activeTab === "inference"
                ? "Inference Lab"
                : activeTab === "pipeline"
                ? "Prompt & Pipeline Logs"
                : activeTab === "adapter"
                ? "Model Adapter"
                : "Paper & Integration"}
            </span>
            <span aria-hidden="true">·</span>
            <span>Detector: {activeDetectorName}</span>
            <span aria-hidden="true">·</span>
            <span>VLM: {activeVlmName}</span>
          </div>

          <div className="flex items-center gap-3 font-mono tabular-nums text-[11px]">
            <span>Conf &ge; {detectorConfig.confThreshold.toFixed(2)}</span>
            <span aria-hidden="true">·</span>
            <span>
              {detectorConfig.mode === "custom-onnx" || (detectorConfig.mode === "backend-api" && detectorConfig.backendYoloMode === "custom-http")
                ? "Custom Fine-Tuned Mode"
                : "Pretrained Evaluation Mode"}
            </span>
          </div>
        </div>
      </div>

      {/* Main Content Container */}
      <main className="mx-auto max-w-[1440px] px-6 py-6">
        {activeTab === "inference" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-7">
              <InferenceCanvas
                sourceMode={sourceMode}
                onChangeSourceMode={handleChangeSourceMode}
                selectedSampleId={selectedSampleId}
                onSelectSample={handleSelectSample}
                detections={detections}
                isContinuous={isContinuous}
                onToggleContinuous={() => setIsContinuous((c) => !c)}
                onDetectFrame={handleDetectFrame}
                isDetecting={isDetecting}
                showZoneGrid={showZoneGrid}
                onToggleZoneGrid={() => setShowZoneGrid((z) => !z)}
                showObjectIds={showObjectIds}
                onToggleObjectIds={() => setShowObjectIds((o) => !o)}
                confThreshold={detectorConfig.confThreshold}
                onChangeConfThreshold={(val) =>
                  setDetectorConfig((prev) => ({ ...prev, confThreshold: val }))
                }
                modelLoadProgress={modelLoadProgress}
              />
            </div>

            <div className="lg:col-span-5">
              <AnalysisPanel
                detections={detections}
                yoloLatencyMs={yoloLatencyMs}
                streamFps={streamFps}
                vlmLatencyMs={vlmLatencyMs}
                vlmAnalysis={vlmAnalysis}
                vlmFrame={vlmFrame}
                vlmError={vlmError}
                yoloError={yoloError}
                isVlmRunning={isVlmRunning}
                onRunVlm={() => void handleRunVlm()}
                activeDetectorName={activeDetectorName}
                activeVlmName={activeVlmName}
                autoSyncMode={vlmConfig.autoSyncMode}
                onChangeAutoSyncMode={(mode) =>
                  setVlmConfig((prev) => ({ ...prev, autoSyncMode: mode }))
                }
                onSwitchToLocalVlm={handleSwitchToLocalVlm}
              />
            </div>
          </div>
        )}

        {activeTab === "pipeline" && (
          <PromptInspectorView
            detections={detections}
            customInstruction={vlmConfig.customInstruction}
            onChangeCustomInstruction={(val) =>
              setVlmConfig((prev) => ({ ...prev, customInstruction: val }))
            }
            vlmAnalysis={vlmAnalysis}
            runLogs={runLogs}
            onClearLogs={() => setRunLogs([])}
          />
        )}

        {activeTab === "adapter" && (
          <ModelAdapterView
            detectorConfig={detectorConfig}
            onUpdateDetectorConfig={(next) =>
              setDetectorConfig((prev) => ({ ...prev, ...next }))
            }
            vlmConfig={vlmConfig}
            onUpdateVlmConfig={(next) =>
              setVlmConfig((prev) => ({ ...prev, ...next }))
            }
            onUploadOnnxFile={handleUploadOnnxFile}
            onnxStatus={onnxStatus}
          />
        )}

        {activeTab === "reference" && <PaperReferenceView />}
      </main>
    </div>
  );
}
