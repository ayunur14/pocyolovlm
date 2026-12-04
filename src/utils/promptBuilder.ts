import type { Detection } from "../types/inference";

export const DEFAULT_VLM_INSTRUCTION =
  "Explain ONLY what is listed in DETECTIONS above from the YOLO detector. Do not mention, count, or infer any person, object, or behavior that is not in DETECTIONS. Summarize the detected labels, counts, confidence scores, and spatial zone distribution, and estimate an engagement score in [0,1] strictly from those detections.";

export function classifyZone(x: number, w: number): "Left Lateral" | "Central" | "Right Lateral" {
  const cx = x + w / 2;
  if (cx < 0.333) return "Left Lateral";
  if (cx > 0.667) return "Right Lateral";
  return "Central";
}

export function buildDetectionGuidedPrompt(
  detections: Detection[],
  customInstruction?: string
): string {
  const lines =
    detections.length > 0
      ? detections
          .map(
            (d) =>
              `[id=${d.id}, cls=${d.label}, conf=${d.confidence.toFixed(2)}, bbox=(${d.bbox.x.toFixed(
                2
              )},${d.bbox.y.toFixed(2)},${d.bbox.w.toFixed(2)},${d.bbox.h.toFixed(2)})]`
          )
          .join(";\n")
      : "[none detected above confidence threshold]";

  const instruction = customInstruction?.trim() || DEFAULT_VLM_INSTRUCTION;
  return `DETECTIONS:\n${lines}\n\nINSTRUCTION:\n${instruction}`;
}

export function getBehaviorColor(label: string): {
  stroke: string;
  fill: string;
  text: string;
  dot: string;
} {
  const normalized = label.toLowerCase();
  if (
    normalized.includes("hand") ||
    normalized === "raising" ||
    normalized === "person" ||
    normalized === "answer" ||
    normalized === "guide"
  ) {
    return {
      stroke: "#2563EB",
      fill: "rgba(37, 99, 235, 0.14)",
      text: "#1D4ED8",
      dot: "bg-blue-600",
    };
  }
  if (normalized.includes("read") || normalized === "book") {
    return {
      stroke: "#0D9488",
      fill: "rgba(13, 148, 136, 0.14)",
      text: "#0F766E",
      dot: "bg-teal-600",
    };
  }
  if (
    normalized.includes("writ") ||
    normalized === "laptop" ||
    normalized === "keyboard" ||
    normalized === "cell phone"
  ) {
    return {
      stroke: "#D97706",
      fill: "rgba(217, 119, 6, 0.14)",
      text: "#B45309",
      dot: "bg-amber-600",
    };
  }
  if (normalized === "discuss" || normalized === "on-stage interaction") {
    return {
      stroke: "#7C3AED",
      fill: "rgba(124, 58, 237, 0.14)",
      text: "#6D28D9",
      dot: "bg-violet-600",
    };
  }
  if (normalized === "teacher") {
    return {
      stroke: "#E11D48",
      fill: "rgba(225, 29, 72, 0.14)",
      text: "#BE123C",
      dot: "bg-rose-600",
    };
  }
  if (normalized === "screen" || normalized === "blackboard") {
    return {
      stroke: "#0891B2",
      fill: "rgba(8, 145, 178, 0.14)",
      text: "#0E7490",
      dot: "bg-cyan-600",
    };
  }
  return {
    stroke: "#475569",
    fill: "rgba(71, 85, 105, 0.12)",
    text: "#334155",
    dot: "bg-slate-600",
  };
}

/**
 * Optional pretrained COCO -> classroom context mapper so users testing
 * pretrained COCO models on classroom imagery can preview how labels map
 * into classroom entities before fine-tuning on SCB2 (hand-raising, reading, writing).
 */
export function mapCocoLabelToClassroom(rawLabel: string): string {
  const lower = rawLabel.toLowerCase();
  if (lower === "person") return "student (person)";
  if (lower === "book") return "reading-material (book)";
  if (lower === "laptop" || lower === "keyboard") return "desk-work (laptop)";
  if (lower === "cell phone") return "phone-distraction (cell phone)";
  return rawLabel;
}
