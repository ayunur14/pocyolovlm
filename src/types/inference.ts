export type InputSourceMode = "sample" | "image" | "video" | "webcam";

export type DetectorBackendMode =
  | "transformers-yolo"
  | "custom-onnx"
  | "backend-api";

export type VlmProviderMode = "gemini" | "browser-smolvlm" | "openai-compatible" | "local-backend";

export type GeminiVlmModel = "gemini-3.1-flash-lite" | "gemini-4-hydrogen";

export interface NormalizedBBox {
  x: number; // top-left x in [0, 1]
  y: number; // top-left y in [0, 1]
  w: number; // width in [0, 1]
  h: number; // height in [0, 1]
}

export interface Detection {
  id: number;
  label: string;
  rawLabel?: string;
  confidence: number;
  bbox: NormalizedBBox;
  zone: "Left Lateral" | "Central" | "Right Lateral";
}

export interface SpatialPattern {
  zone: string;
  observation: string;
  activityLevel: "High" | "Moderate" | "Low" | string;
}

export interface VlmAnalysis {
  engagementScore: number | null;
  engagementLevel: "High" | "Moderate" | "Low" | string;
  narrativeSummary: string;
  behaviorDistributionSummary: string;
  spatialPatterns: SpatialPattern[];
  actionableInsights: string[];
}

export interface DetectorConfig {
  mode: DetectorBackendMode;
  transformersModelId: string;
  confThreshold: number;
  iouThreshold: number;
  mapCocoToClassroom: boolean;
  customOnnxFileName: string | null;
  customOnnxClassNames: string;
  customOnnxInputSize: number;
  backendYoloMode: "server-gemini-vision" | "custom-http";
  customBackendYoloUrl: string;
}

export type VlmAutoSyncMode = "on-change" | "interval-5" | "interval-10" | "manual";

export interface VlmConfig {
  provider: VlmProviderMode;
  geminiModel: GeminiVlmModel;
  customEndpointUrl: string;
  customModelName: string;
  customBearerToken: string;
  customInstruction: string;
  autoSyncMode: VlmAutoSyncMode;
}

export interface InferenceRunLog {
  id: string;
  timestamp: string;
  sourceLabel: string;
  detectorName: string;
  vlmName: string;
  detectionCount: number;
  yoloLatencyMs: number;
  vlmLatencyMs: number | null;
  engagementScore: number | null;
  promptText: string;
  analysis: VlmAnalysis | null;
}

export interface SampleScene {
  id: string;
  title: string;
  subtitle: string;
  imagePath: string;
  paperContext: string;
}
