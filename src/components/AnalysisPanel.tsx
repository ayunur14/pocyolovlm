import { AlertCircle, CheckCircle2, Loader2, Play } from "lucide-react";
import type { Detection, VlmAnalysis, VlmAutoSyncMode } from "../types/inference";
import { getBehaviorColor } from "../utils/promptBuilder";

interface AnalysisPanelProps {
  detections: Detection[];
  yoloLatencyMs: number | null;
  streamFps: number | null;
  vlmLatencyMs: number | null;
  vlmAnalysis: VlmAnalysis | null;
  vlmFrame: { id: number; videoTime?: number; detections: number } | null;
  vlmError: string | null;
  yoloError: string | null;
  isVlmRunning: boolean;
  onRunVlm: () => void;
  activeDetectorName: string;
  activeVlmName: string;
  autoSyncMode: VlmAutoSyncMode;
  onChangeAutoSyncMode: (mode: VlmAutoSyncMode) => void;
  onSwitchToLocalVlm?: () => void;
}

export function AnalysisPanel({
  detections,
  yoloLatencyMs,
  streamFps,
  vlmLatencyMs,
  vlmAnalysis,
  vlmFrame,
  vlmError,
  yoloError,
  isVlmRunning,
  onRunVlm,
  activeDetectorName,
  activeVlmName,
  autoSyncMode,
  onChangeAutoSyncMode,
  onSwitchToLocalVlm,
}: AnalysisPanelProps) {
  const score = vlmAnalysis?.engagementScore ?? null;
  const level = vlmAnalysis?.engagementLevel ?? null;

  const scoreColor =
    score === null
      ? "bg-slate-300"
      : score >= 0.7
      ? "bg-emerald-600"
      : score >= 0.45
      ? "bg-amber-600"
      : "bg-red-600";

  const levelTextColor =
    level === "High"
      ? "text-emerald-700"
      : level === "Moderate"
      ? "text-amber-700"
      : level === "Low"
      ? "text-red-700"
      : "text-slate-700";

  // Aggregate counts by class
  const classCounts = detections.reduce<Record<string, number>>((acc, d) => {
    acc[d.label] = (acc[d.label] || 0) + 1;
    return acc;
  }, {});

  return (
    <aside className="flex flex-col gap-4">
      {/* Telemetry Strip (4-metric flat grid) */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-px overflow-hidden rounded-xl border border-slate-200 bg-slate-200">
        <div className="bg-white p-3">
          <p className="text-[11px] font-medium text-slate-500">YOLO Latency</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {yoloLatencyMs !== null ? `${yoloLatencyMs} ms` : "—"}
          </p>
        </div>
        <div className="bg-white p-3">
          <p className="text-[11px] font-medium text-slate-500">Stream FPS</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {streamFps !== null ? streamFps.toFixed(1) : "—"}
          </p>
        </div>
        <div className="bg-white p-3">
          <p className="text-[11px] font-medium text-slate-500">Detections</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {detections.length}
          </p>
        </div>
        <div className="bg-white p-3">
          <p className="text-[11px] font-medium text-slate-500">VLM Latency</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {vlmLatencyMs !== null ? `${vlmLatencyMs} ms` : "—"}
          </p>
        </div>
      </div>

      {/* Errors */}
      {(yoloError || vlmError) && (
        <div className="flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 p-3.5 text-xs text-red-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <div className="space-y-2">
            {yoloError && <p>Detector error: {yoloError}</p>}
            {vlmError && <p>VLM error: {vlmError}</p>}
            {vlmError && (vlmError.includes("429") || vlmError.includes("Quota")) && onSwitchToLocalVlm && (
              <button
                type="button"
                onClick={onSwitchToLocalVlm}
                className="rounded-md bg-slate-900 px-3 py-1.5 text-[11px] font-medium text-white hover:bg-slate-800 transition-colors"
              >
                Switch to Local Browser VLM (SmolVLM-256M · Free)
              </button>
            )}
          </div>
        </div>
      )}

      {/* Macro-Level VLM Semantic Engagement Card */}
      <div className="rounded-xl border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              VLM Explanation & Visual Context
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 truncate max-w-[260px]">
              {activeVlmName} · Counts from YOLO, narrative from VLM
            </p>
          </div>

          <div className="flex items-center gap-2">
            <select
              aria-label="VLM Auto-Sync Mode"
              value={autoSyncMode}
              onChange={(e) => onChangeAutoSyncMode(e.target.value as VlmAutoSyncMode)}
              className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-xs text-slate-700 focus-visible:outline-2 focus-visible:outline-blue-600"
            >
              <option value="on-change">Realtime · latest YOLO frame (~1s)</option>
              <option value="interval-5">Auto every 5s</option>
              <option value="interval-10">Auto every 10s</option>
              <option value="manual">Manual Only</option>
            </select>
            <button
              type="button"
              onClick={onRunVlm}
              disabled={isVlmRunning}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              {isVlmRunning ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
              ) : (
                <Play className="h-3.5 w-3.5 text-blue-600" />
              )}
              <span>Run VLM</span>
            </button>
          </div>
        </div>

        {vlmFrame && (
          <p data-testid="vlm-frame" data-frame-id={vlmFrame.id} data-video-time={vlmFrame.videoTime}
            className="mt-3 text-[11px] font-mono text-slate-500">
            Frame #{vlmFrame.id}{vlmFrame.videoTime !== undefined ? ` · Video ${vlmFrame.videoTime.toFixed(1)}s` : ""}
            {` · ${vlmFrame.detections} YOLO detections`}{isVlmRunning ? " · Updating…" : ""}
          </p>
        )}

        {isVlmRunning && !vlmAnalysis ? (
          <div className="space-y-3 py-6">
            <div className="h-4 w-2/5 animate-pulse rounded bg-slate-100" />
            <div className="h-2 w-full animate-pulse rounded bg-slate-100" />
            <div className="h-14 w-full animate-pulse rounded bg-slate-100" />
          </div>
        ) : vlmAnalysis ? (
          <div className="space-y-4 pt-3.5">
            {/* Engagement Score Bar */}
            <div>
              <div className="flex items-baseline justify-between">
                <span className="text-xs font-medium text-slate-600">
                  Engagement Score [0, 1]
                </span>
                <div className="flex items-baseline gap-2">
                  <span className={`text-xs font-semibold ${levelTextColor}`}>
                    {vlmAnalysis.engagementLevel} Engagement
                  </span>
                  <span className="text-slate-300" aria-hidden="true">·</span>
                  <span className="font-mono text-base font-bold tabular-nums text-slate-900">
                    {vlmAnalysis.engagementScore?.toFixed(2) ?? "N/A"}
                  </span>
                </div>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className={`h-full transition-all duration-300 ${scoreColor}`}
                  style={{
                    width: `${Math.max(0, Math.min(100, (vlmAnalysis.engagementScore ?? 0) * 100))}%`,
                  }}
                />
              </div>
            </div>

            {/* Narrative Summary */}
            <div className="space-y-1">
              <p className="text-xs font-semibold text-slate-800">
                Explanation of YOLO Detections
              </p>
              <p className="text-xs leading-relaxed text-slate-600">
                {vlmAnalysis.narrativeSummary}
              </p>
              {vlmAnalysis.behaviorDistributionSummary && (
                <p className="text-[11px] text-slate-500">
                  {vlmAnalysis.behaviorDistributionSummary}
                </p>
              )}
            </div>

            {/* Spatial Patterns */}
            {vlmAnalysis.spatialPatterns && vlmAnalysis.spatialPatterns.length > 0 && (
              <div className="space-y-1.5 border-t border-slate-100 pt-3">
                <p className="text-xs font-semibold text-slate-800">
                  Spatial Participation Patterns
                </p>
                <div className="divide-y divide-slate-100">
                  {vlmAnalysis.spatialPatterns.map((sp, i) => (
                    <div
                      key={`${sp.zone}-${i}`}
                      className="flex items-start justify-between gap-3 py-1.5 text-xs"
                    >
                      <div>
                        <span className="font-medium text-slate-800">{sp.zone}</span>
                        <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
                        <span className="text-slate-600">{sp.observation}</span>
                      </div>
                      <span className="shrink-0 font-mono text-[11px] font-medium text-slate-700">
                        {sp.activityLevel}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Actionable Pedagogical Insights */}
            {vlmAnalysis.actionableInsights && vlmAnalysis.actionableInsights.length > 0 && (
              <div className="space-y-1.5 border-t border-slate-100 pt-3">
                <p className="text-xs font-semibold text-slate-800">
                  Pedagogical Recommendations
                </p>
                <ul className="space-y-1.5">
                  {vlmAnalysis.actionableInsights.map((tip, idx) => (
                    <li
                      key={idx}
                      className="flex items-start gap-2 text-xs leading-relaxed text-slate-600"
                    >
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-600" />
                      <span>{tip}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        ) : (
          <div className="py-6 text-center">
            <p className="text-xs font-medium text-slate-700">
              No VLM explanation generated yet.
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Run YOLO detection first, then click Analyze with VLM to explain only what YOLO detected.
            </p>
          </div>
        )}
      </div>

      {/* Micro-Level Detections Table */}
      <div className="rounded-xl border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Micro-Level YOLO Detections
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 truncate max-w-[260px]">
              {activeDetectorName}
            </p>
          </div>
          {Object.keys(classCounts).length > 0 && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
              {Object.entries(classCounts).map(([label, count], idx) => (
                <span key={label} className="font-mono tabular-nums">
                  {idx > 0 && <span className="mr-2 text-slate-300">·</span>}
                  {label}: <strong className="text-slate-900">{count}</strong>
                </span>
              ))}
            </div>
          )}
        </div>

        {detections.length === 0 ? (
          <div className="px-4 py-8 text-center text-xs text-slate-500">
            No objects detected above confidence threshold. Lower the Conf slider or click Detect Frame.
          </div>
        ) : (
          <div className="max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-50 text-[11px] font-medium text-slate-500 border-b border-slate-100">
                <tr>
                  <th className="px-4 py-2">ID</th>
                  <th className="px-2 py-2">Class</th>
                  <th className="px-2 py-2 text-right">Conf</th>
                  <th className="px-2 py-2">Zone</th>
                  <th className="px-4 py-2 text-right">BBox (x, y, w, h)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {detections.map((d) => {
                  const color = getBehaviorColor(d.label);
                  return (
                    <tr key={d.id} className="h-9 hover:bg-slate-50/80">
                      <td className="px-4 py-1.5 font-mono tabular-nums text-slate-500">
                        #{d.id}
                      </td>
                      <td className="px-2 py-1.5 font-medium text-slate-900">
                        <span className="inline-flex items-center gap-1.5">
                          <span className={`h-2 w-2 rounded-xs ${color.dot}`} />
                          <span>{d.label}</span>
                        </span>
                      </td>
                      <td className="px-2 py-1.5 text-right font-mono tabular-nums text-slate-700">
                        {d.confidence.toFixed(2)}
                      </td>
                      <td className="px-2 py-1.5 text-slate-600 whitespace-nowrap">
                        {d.zone}
                      </td>
                      <td className="px-4 py-1.5 text-right font-mono text-[11px] tabular-nums text-slate-500 whitespace-nowrap">
                        ({d.bbox.x.toFixed(2)}, {d.bbox.y.toFixed(2)}, {d.bbox.w.toFixed(2)},{" "}
                        {d.bbox.h.toFixed(2)})
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </aside>
  );
}
