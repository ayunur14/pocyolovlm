import {
  Camera,
  Film,
  Image as ImageIcon,
  Layers,
  Pause,
  Play,
  RefreshCw,
  Square,
  Upload,
  VideoOff,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ChangeEvent } from "react";
import { SAMPLE_SCENES } from "../data/sampleScenes";
import type { Detection, InputSourceMode } from "../types/inference";
import { getBehaviorColor } from "../utils/promptBuilder";

interface InferenceCanvasProps {
  sourceMode: InputSourceMode;
  onChangeSourceMode: (mode: InputSourceMode) => void;
  selectedSampleId: string;
  onSelectSample: (sampleId: string) => void;
  detections: Detection[];
  isContinuous: boolean;
  onToggleContinuous: () => void;
  onDetectFrame: (canvas: HTMLCanvasElement, sourceLabel: string, videoTime?: number) => Promise<void>;
  isDetecting: boolean;
  showZoneGrid: boolean;
  onToggleZoneGrid: () => void;
  showObjectIds: boolean;
  onToggleObjectIds: () => void;
  confThreshold: number;
  onChangeConfThreshold: (val: number) => void;
  modelLoadProgress: string | null;
}

export function InferenceCanvas({
  sourceMode,
  onChangeSourceMode,
  selectedSampleId,
  onSelectSample,
  detections,
  isContinuous,
  onToggleContinuous,
  onDetectFrame,
  isDetecting,
  showZoneGrid,
  onToggleZoneGrid,
  showObjectIds,
  onToggleObjectIds,
  confThreshold,
  onChangeConfThreshold,
  modelLoadProgress,
}: InferenceCanvasProps) {
  const [uploadedImageUrl, setUploadedImageUrl] = useState<string | null>(null);
  const [uploadedImageName, setUploadedImageName] = useState<string>("Uploaded Image");
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);
  const [uploadedVideoName, setUploadedVideoName] = useState<string>("Uploaded Video");
  const [videoError, setVideoError] = useState<string | null>(null);
  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const [videoPlaying, setVideoPlaying] = useState(false);
  const [mediaSize, setMediaSize] = useState<{ w: number; h: number }>({ w: 1280, h: 720 });
  const [imageLoadError, setImageLoadError] = useState(false);

  const imgRef = useRef<HTMLImageElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/local/config", { signal: controller.signal }).then(async (response) => {
      if (!response.ok) throw new Error("Cannot load local video configuration");
      const config = await response.json();
      setUploadedVideoUrl(config.videoUrl);
      setUploadedVideoName(config.videoName);
    }).catch((error) => { if (!controller.signal.aborted) setVideoError(String(error)); });
    return () => controller.abort();
  }, []);

  useEffect(() => () => { if (uploadedVideoUrl?.startsWith("blob:")) URL.revokeObjectURL(uploadedVideoUrl); }, [uploadedVideoUrl]);
  useEffect(() => () => { if (uploadedImageUrl?.startsWith("blob:")) URL.revokeObjectURL(uploadedImageUrl); }, [uploadedImageUrl]);

  const activeSample =
    SAMPLE_SCENES.find((s) => s.id === selectedSampleId) ?? SAMPLE_SCENES[0];

  const activeSourceLabel =
    sourceMode === "sample"
      ? activeSample.title
      : sourceMode === "image"
      ? uploadedImageName
      : sourceMode === "video"
      ? uploadedVideoName
      : "Live Webcam";

  // Stop webcam stream when leaving webcam mode
  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setWebcamActive(false);
  }, []);

  const startWebcam = useCallback(async () => {
    setWebcamError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setMediaSize({
          w: videoRef.current.videoWidth || 1280,
          h: videoRef.current.videoHeight || 720,
        });
      }
      setWebcamActive(true);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Camera permission denied or no webcam device detected.";
      setWebcamError(msg);
      setWebcamActive(false);
    }
  }, []);

  useEffect(() => {
    if (sourceMode !== "webcam") {
      stopWebcam();
    }
    return () => {
      stopWebcam();
    };
  }, [sourceMode, stopWebcam]);

  // Capture current active frame onto an offscreen canvas for YOLO & VLM
  const captureCurrentFrame = useCallback((): {
    canvas: HTMLCanvasElement;
    label: string;
    videoTime?: number;
  } | null => {
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement("canvas");
    }
    const canvas = captureCanvasRef.current;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;

    if (sourceMode === "sample" || sourceMode === "image") {
      const img = imgRef.current;
      if (!img || !img.complete || img.naturalWidth === 0) return null;
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      return { canvas, label: activeSourceLabel };
    }

    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth === 0) return null;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return { canvas, label: activeSourceLabel, videoTime: video.currentTime };
  }, [activeSourceLabel, sourceMode]);

  // Draw bounding boxes & optional 3-zone grid overlay whenever detections or media size change
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const w = mediaSize.w || 1280;
    const h = mediaSize.h || 720;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    if (showZoneGrid) {
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
      ctx.lineWidth = Math.max(1.5, w / 700);
      ctx.setLineDash([8, 8]);
      const third = w / 3;
      ctx.beginPath();
      ctx.moveTo(third, 0);
      ctx.lineTo(third, h);
      ctx.moveTo(third * 2, 0);
      ctx.lineTo(third * 2, h);
      ctx.stroke();

      ctx.setLineDash([]);
      const fontSize = Math.max(12, Math.round(w / 72));
      ctx.font = `600 ${fontSize}px "Plus Jakarta Sans", sans-serif`;
      const zones = ["Left Lateral", "Central Rows", "Right Lateral"];
      zones.forEach((z, idx) => {
        const zx = idx * third + 14;
        ctx.fillStyle = "rgba(15, 23, 42, 0.65)";
        const tw = ctx.measureText(z).width + 16;
        ctx.fillRect(zx, 12, tw, fontSize + 12);
        ctx.fillStyle = "#F8FAFC";
        ctx.fillText(z, zx + 8, 12 + fontSize);
      });
      ctx.restore();
    }

    const lineWidth = Math.max(2, Math.round(w / 450));
    const fontSize = Math.max(12, Math.round(w / 68));
    ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;

    for (const det of detections) {
      const x = Math.max(0, Math.min(1, det.bbox.x));
      const y = Math.max(0, Math.min(1, det.bbox.y));
      const bx = x * w;
      const by = y * h;
      const bw = Math.max(0, Math.min(1 - x, det.bbox.w)) * w;
      const bh = Math.max(0, Math.min(1 - y, det.bbox.h)) * h;
      const colors = getBehaviorColor(det.label);

      ctx.fillStyle = colors.fill;
      ctx.fillRect(bx, by, bw, bh);

      ctx.strokeStyle = colors.stroke;
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(bx, by, bw, bh);

      const prefix = showObjectIds ? `#${det.id} ` : "";
      const tagText = `${prefix}${det.label} ${det.confidence.toFixed(2)}`;
      const textWidth = ctx.measureText(tagText).width;
      const tagHeight = fontSize + 10;
      const tagX = Math.max(0, Math.min(bx, w - textWidth - 12));
      const tagY = Math.max(0, Math.min(by - tagHeight >= 0 ? by - tagHeight : by, h - tagHeight));

      ctx.fillStyle = colors.stroke;
      ctx.fillRect(tagX, tagY, textWidth + 12, tagHeight);

      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(tagText, tagX + 6, tagY + fontSize + 1);
    }
  }, [detections, mediaSize, showZoneGrid, showObjectIds]);

  // Continuous loop for video / webcam
  useEffect(() => {
    if (!isContinuous) return;
    let cancelled = false;
    let timerId: number | null = null;

    const tick = async () => {
      if (cancelled) return;
      const video = videoRef.current;
      const frame = sourceMode === "video" && (!video || video.paused || video.ended)
        ? null : captureCurrentFrame();
      if (frame) {
        await onDetectFrame(frame.canvas, frame.label, frame.videoTime);
      }
      if (!cancelled) {
        timerId = window.setTimeout(tick, frame ? 0 : 50);
      }
    };

    tick();
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [isContinuous, captureCurrentFrame, onDetectFrame, sourceMode]);

  // Re-run YOLO on still image/sample when confidence threshold changes
  useEffect(() => {
    if (isContinuous) return;
    if (sourceMode !== "sample" && sourceMode !== "image") return;
    const img = imgRef.current;
    if (!img || !img.complete || img.naturalWidth === 0) return;

    const timer = window.setTimeout(() => {
      const frame = captureCurrentFrame();
      if (frame) {
        void onDetectFrame(frame.canvas, frame.label, frame.videoTime);
      }
    }, 220);

    return () => window.clearTimeout(timer);
  }, [confThreshold, isContinuous, sourceMode, captureCurrentFrame, onDetectFrame]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const objectUrl = URL.createObjectURL(file);

    if (sourceMode === "video" || file.type.startsWith("video/")) {
      setVideoError(null);
      setUploadedVideoUrl(objectUrl);
      setUploadedVideoName(file.name);
      onChangeSourceMode("video");
      setVideoPlaying(false);
    } else {
      setUploadedImageUrl(objectUrl);
      setUploadedImageName(file.name);
      setImageLoadError(false);
      onChangeSourceMode("image");
    }
    e.target.value = "";
  };

  const handleSingleDetect = async () => {
    const frame = captureCurrentFrame();
    if (!frame) return;
    await onDetectFrame(frame.canvas, frame.label, frame.videoTime);
  };

  const toggleVideoLoop = async () => {
    if (sourceMode === "video" && videoRef.current) {
      if (isContinuous) videoRef.current.pause();
      else {
        if (videoRef.current.ended) videoRef.current.currentTime = 0;
        try { await videoRef.current.play(); }
        catch (error) { setVideoError(String(error)); return; }
      }
    }
    onToggleContinuous();
  };

  const handleImageLoaded = () => {
    setImageLoadError(false);
    const img = imgRef.current;
    if (img && img.naturalWidth > 0) {
      setMediaSize({ w: img.naturalWidth, h: img.naturalHeight });
      // Auto-run detection on sample scene selection
      if (sourceMode === "sample" || sourceMode === "image") {
        const frame = captureCurrentFrame();
        if (frame) {
          void onDetectFrame(frame.canvas, frame.label, frame.videoTime);
        }
      }
    }
  };

  return (
    <section className="flex flex-col gap-4">
      {videoError && <p role="alert" className="text-sm text-red-700">{videoError}</p>}
      {/* Source Mode Segmented Bar + Threshold Quick Control */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-3">
        <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1">
          <button
            type="button"
            onClick={() => onChangeSourceMode("sample")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              sourceMode === "sample"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            <span>Sample Scenes</span>
          </button>
          <button
            type="button"
            onClick={() => onChangeSourceMode("image")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              sourceMode === "image"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <ImageIcon className="h-3.5 w-3.5" />
            <span>Image Upload</span>
          </button>
          <button
            type="button"
            onClick={() => onChangeSourceMode("video")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              sourceMode === "video"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Film className="h-3.5 w-3.5" />
            <span>Video File</span>
          </button>
          <button
            type="button"
            onClick={() => onChangeSourceMode("webcam")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              sourceMode === "webcam"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Camera className="h-3.5 w-3.5" />
            <span>Live Webcam</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
          <label className="flex items-center gap-2 whitespace-nowrap">
            <span className="font-medium text-slate-700">Conf</span>
            <input
              type="range"
              min={0.15}
              max={0.85}
              step={0.05}
              value={confThreshold}
              onChange={(e) => onChangeConfThreshold(Number(e.target.value))}
              className="w-24 cursor-pointer"
            />
            <span className="w-9 font-mono tabular-nums text-slate-900">
              {confThreshold.toFixed(2)}
            </span>
          </label>

          <button
            type="button"
            onClick={onToggleZoneGrid}
            className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              showZoneGrid
                ? "border-blue-200 bg-blue-50 text-blue-700"
                : "border-slate-200 bg-white text-slate-600 hover:text-slate-900"
            }`}
          >
            Zone Grid
          </button>

          <button
            type="button"
            onClick={onToggleObjectIds}
            className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              showObjectIds
                ? "border-blue-200 bg-blue-50 text-blue-700"
                : "border-slate-200 bg-white text-slate-600 hover:text-slate-900"
            }`}
          >
            Object IDs
          </button>
        </div>
      </div>

      {/* Main Viewport Canvas Container */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950">
        <div className="relative aspect-video w-full flex items-center justify-center bg-slate-900">
          {(sourceMode === "sample" || (sourceMode === "image" && uploadedImageUrl)) && !imageLoadError ? (
            <img
              ref={imgRef}
              src={sourceMode === "sample" ? activeSample.imagePath : uploadedImageUrl!}
              alt={activeSourceLabel}
              referrerPolicy="no-referrer"
              onLoad={handleImageLoaded}
              onError={() => setImageLoadError(true)}
              className="h-full w-full object-contain select-none"
            />
          ) : sourceMode === "image" && !uploadedImageUrl ? (
            <div className="flex flex-col items-center justify-center gap-3 p-8 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-slate-700 bg-slate-800 text-slate-300">
                <Upload className="h-5 w-5" />
              </div>
              <div className="space-y-1">
                <p className="text-sm font-semibold text-white">Upload Classroom Image</p>
                <p className="text-xs text-slate-400">
                  Supports JPG, PNG, or WebP frames to test YOLO detection and VLM scoring.
                </p>
              </div>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 transition-colors"
              >
                Choose Image File
              </button>
            </div>
          ) : sourceMode === "video" && !uploadedVideoUrl ? (
            <div className="flex flex-col items-center justify-center gap-3 p-8 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-slate-700 bg-slate-800 text-slate-300">
                <Film className="h-5 w-5" />
              </div>
              <div className="space-y-1">
                <p className="text-sm font-semibold text-white">Upload Classroom Video</p>
                <p className="text-xs text-slate-400">
                  Play MP4 or WebM classroom footage with real-time frame-by-frame YOLO overlay.
                </p>
              </div>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 transition-colors"
              >
                Choose Video File
              </button>
            </div>
          ) : sourceMode === "video" && uploadedVideoUrl ? (
            <video
              ref={videoRef}
              src={uploadedVideoUrl}
              controls
              playsInline
              muted
              onError={() => setVideoError("Video could not be played. Check the file path and browser codec support.")}
              onLoadedData={() => { void handleSingleDetect(); }}
              onEnded={() => { if (isContinuous) onToggleContinuous(); }}
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                if (v.videoWidth > 0) {
                  setMediaSize({ w: v.videoWidth, h: v.videoHeight });
                }
              }}
              onPlay={() => setVideoPlaying(true)}
              onPause={() => setVideoPlaying(false)}
              className="h-full w-full object-contain"
            />
          ) : sourceMode === "webcam" ? (
            <>
              <video
                ref={videoRef}
                playsInline
                muted
                className={`h-full w-full object-contain ${webcamActive ? "block" : "hidden"}`}
              />
              {!webcamActive && (
                <div className="flex flex-col items-center justify-center gap-3 p-8 text-center">
                  <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-slate-700 bg-slate-800 text-slate-300">
                    {webcamError ? (
                      <VideoOff className="h-5 w-5 text-amber-400" />
                    ) : (
                      <Camera className="h-5 w-5" />
                    )}
                  </div>
                  <div className="max-w-sm space-y-1">
                    <p className="text-sm font-semibold text-white">
                      {webcamError ? "Camera Unavailable" : "Real-Time Webcam Stream"}
                    </p>
                    <p className="text-xs text-slate-400">
                      {webcamError ||
                        "Enable your local camera to test real-time YOLO bounding boxes and periodic VLM classroom analysis."}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={startWebcam}
                    className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 transition-colors"
                  >
                    Start Camera
                  </button>
                </div>
              )}
            </>
          ) : (
            <div className="flex flex-col items-center justify-center gap-2 p-8 text-center text-slate-400">
              <ImageIcon className="h-8 w-8 text-slate-500" />
              <p className="text-sm font-medium text-slate-200">{activeSourceLabel}</p>
              <p className="text-xs">Image preview could not be loaded.</p>
            </div>
          )}

          {/* Synchronized Bounding Box Overlay */}
          <canvas
            ref={overlayCanvasRef}
            data-testid="detection-overlay"
            data-detection-count={detections.length}
            className="pointer-events-none absolute inset-0 h-full w-full object-contain"
          />

          {/* Model Downloading / Initialization Overlay Banner */}
          {modelLoadProgress && (
            <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex items-center justify-between rounded-lg bg-slate-950/85 px-3 py-2 text-xs text-slate-100 backdrop-blur-sm border border-slate-700/80">
              <span className="truncate font-mono">{modelLoadProgress}</span>
            </div>
          )}
        </div>

        {/* Viewport Footer Action Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 bg-slate-900 px-4 py-2.5 text-xs text-slate-300">
          <div className="flex items-center gap-2 min-w-0">
            <span className="font-medium text-white truncate">{activeSourceLabel}</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span className="font-mono tabular-nums text-slate-400">
              {mediaSize.w}x{mediaSize.h}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {(sourceMode === "image" || sourceMode === "video") && (
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
              >
                <Upload className="h-3.5 w-3.5" />
                <span>{sourceMode === "video" ? "Load Video" : "Load Image"}</span>
              </button>
            )}

            {sourceMode === "webcam" && webcamActive && (
              <button
                type="button"
                onClick={stopWebcam}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
              >
                <Square className="h-3.5 w-3.5" />
                <span>Stop Camera</span>
              </button>
            )}

            {(sourceMode === "webcam" || sourceMode === "video") && (
              <button
                type="button"
                onClick={() => void toggleVideoLoop()}
                disabled={
                  (sourceMode === "webcam" && !webcamActive) ||
                  (sourceMode === "video" && !uploadedVideoUrl)
                }
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 disabled:opacity-40 ${
                  isContinuous
                    ? "bg-amber-600 text-white hover:bg-amber-700"
                    : "bg-teal-600 text-white hover:bg-teal-700"
                }`}
              >
                {isContinuous ? (
                  <>
                    <Pause className="h-3.5 w-3.5" />
                    <span>Pause Loop</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" />
                    <span>
                      {sourceMode === "video" && !videoPlaying
                        ? "Start Real-Time Loop"
                        : "Run Real-Time Loop"}
                    </span>
                  </>
                )}
              </button>
            )}

            <button
              type="button"
              onClick={handleSingleDetect}
              disabled={isDetecting}
              className="inline-flex items-center gap-1.5 rounded-md bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isDetecting ? "animate-spin" : ""}`} />
              <span>{isDetecting ? "Detecting..." : "Detect Frame"}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Hidden shared file input */}
      <input
        ref={fileInputRef}
        type="file"
        accept={sourceMode === "video" ? "video/*" : "image/*"}
        onChange={handleFileChange}
        className="hidden"
      />

      {/* Sample Scenes Picker Strip */}
      {sourceMode === "sample" && (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {SAMPLE_SCENES.map((scene) => {
            const active = scene.id === activeSample.id;
            return (
              <button
                key={scene.id}
                type="button"
                onClick={() => {
                  setImageLoadError(false);
                  onSelectSample(scene.id);
                }}
                className={`group flex flex-col overflow-hidden rounded-xl border text-left transition-colors ${
                  active
                    ? "border-blue-600 bg-blue-50/40"
                    : "border-slate-200 bg-white hover:border-slate-300"
                }`}
              >
                <div className="aspect-video w-full overflow-hidden bg-slate-200">
                  <img
                    src={scene.imagePath}
                    alt={scene.title}
                    referrerPolicy="no-referrer"
                    className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                  />
                </div>
                <div className="p-3">
                  <p className="text-xs font-semibold text-slate-900 truncate">
                    {scene.title}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500 line-clamp-2">
                    {scene.subtitle}
                  </p>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
