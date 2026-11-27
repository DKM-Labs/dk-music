import { useEffect, useRef, useState } from "react";
import { Activity, ChevronDown, ChevronUp, Cpu, RotateCcw, Square, Terminal } from "lucide-react";
import type { Job, SystemStatus } from "../types/studio";

interface BottomStatusBarProps {
  status: SystemStatus | null;
  jobs: Job[];
  logs: string[];
  onClearLogs: () => void;
  onCancelJob?: (jobId: string) => Promise<void>;
  onRetryJob?: (jobId: string) => Promise<void>;
  onOpenLibrary?: () => void;
}

export function BottomStatusBar({
  status,
  jobs,
  logs,
  onClearLogs,
  onCancelJob,
  onRetryJob,
  onOpenLibrary,
}: BottomStatusBarProps) {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const logEndRef = useRef<HTMLDivElement | null>(null);

  const runningJob = jobs.find((j) => j.status === "running") ?? status?.active_job ?? null;
  const queuedCount = jobs.filter((j) => j.status === "queued").length;
  const failedJobs = jobs.filter((j) => j.status === "failed");
  const latestFailed = failedJobs[0] ?? null;
  const isBusy =
    runningJob !== null ||
    status?.activity?.phase === "loading" ||
    status?.activity?.phase === "generating" ||
    !status?.ready;

  useEffect(() => {
    if (!runningJob) return;
    setNowSec(Date.now() / 1000);
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 200);
    return () => window.clearInterval(id);
  }, [runningJob?.id]);

  useEffect(() => {
    if (drawerOpen) {
      logEndRef.current?.scrollIntoView({ block: "end" });
    }
  }, [drawerOpen, logs.length]);

  const elapsedSec =
    runningJob?.started_at != null ? Math.max(0, nowSec - runningJob.started_at) : null;

  let badgeLabel = "Idle";
  let dotColor = "var(--color-ok)";
  let pulse = false;

  if (status?.error) {
    badgeLabel = "Error";
    dotColor = "var(--color-err)";
  } else if (!status?.ready) {
    badgeLabel = "Starting";
    dotColor = "var(--color-accent)";
    pulse = true;
  } else if (runningJob) {
    badgeLabel = "Generating";
    dotColor = "var(--color-accent)";
    pulse = true;
  } else if (queuedCount > 0) {
    badgeLabel = "Queued";
    dotColor = "var(--color-accent)";
    pulse = true;
  }

  const activityText = status?.error
    ? status.error
    : !status?.ready
      ? status?.activity?.detail || status?.message || "Starting local engine..."
      : runningJob
        ? runningJob.step || "Processing..."
        : queuedCount > 0
          ? `${queuedCount} pending in queue`
          : status.activity?.detail ||
            (status.activity?.loaded_in_vram ? "Idle · Model loaded in VRAM" : "Idle · Ready");

  const latestRawLine =
    logs.length > 0
      ? logs[logs.length - 1]
      : status?.activity?.last_log || "";

  const gpu = status?.gpu;
  const vramText =
    gpu && gpu.vram_free_mb != null && gpu.vram_total_mb > 0
      ? `${((gpu.vram_total_mb - gpu.vram_free_mb) / 1024).toFixed(1)} / ${(gpu.vram_total_mb / 1024).toFixed(1)} GB VRAM`
      : gpu?.name || "CUDA";

  return (
    <div className="shrink-0 flex flex-col" style={{ backgroundColor: "var(--color-paper)" }}>
      {drawerOpen && (
        <div
          className="border-t kiln-seam px-4 py-2.5 flex flex-col gap-2"
          style={{ backgroundColor: "var(--color-paper-2)" }}
        >
          <div className="flex items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-medium">
              <Terminal className="w-3.5 h-3.5" style={{ color: "var(--color-accent)" }} />
              <span>Live engine activity ({logs.length})</span>
            </div>
            <div className="flex items-center gap-3">
              {logs.length > 0 && (
                <button
                  type="button"
                  onClick={onClearLogs}
                  className="text-[11px] hover:underline"
                  style={{ color: "var(--color-muted)" }}
                >
                  Clear
                </button>
              )}
              <button
                type="button"
                onClick={() => setDrawerOpen(false)}
                className="text-[11px] hover:underline"
                style={{ color: "var(--color-muted)" }}
              >
                Hide
              </button>
            </div>
          </div>

          <div
            className="h-40 overflow-y-auto kiln-scroll rounded-lg p-2.5 kiln-mono text-[11px] leading-relaxed"
            style={{ backgroundColor: "var(--color-paper)", color: "var(--color-ink-2)" }}
          >
            {logs.length === 0 ? (
              <div style={{ color: "var(--color-muted)" }}>
                {latestRawLine || "Waiting for model activity events..."}
              </div>
            ) : (
              logs.slice(-80).map((line, idx) => (
                <div key={idx} className="truncate" title={line}>
                  {line}
                </div>
              ))
            )}
            <div ref={logEndRef} />
          </div>
        </div>
      )}

      <footer
        aria-label="Real-time model activity status"
        className="h-9 border-t kiln-seam px-3 sm:px-4 flex items-center justify-between gap-3 text-xs select-none"
      >
        {/* Left: Live Phase, Current Step, Progress & Timer */}
        <div className="flex items-center gap-2.5 min-w-0 flex-1">
          <span className="inline-flex items-center gap-1.5 shrink-0 font-medium">
            <span
              className={`w-2 h-2 rounded-full ${pulse ? "animate-pulse" : ""}`}
              style={{ backgroundColor: dotColor }}
            />
            <span>{badgeLabel}</span>
          </span>

          <span className="truncate" style={{ color: isBusy ? "var(--color-ink)" : "var(--color-muted)" }}>
            {activityText}
          </span>

          {runningJob && (
            <div className="flex items-center gap-2 shrink-0">
              <div
                className="hidden sm:block w-20 h-1.5 rounded-full overflow-hidden"
                style={{ backgroundColor: "var(--color-paper-2)" }}
              >
                <div
                  className="h-full kiln-heat-bar transition-all duration-300"
                  style={{ width: `${Math.max(4, runningJob.progress)}%` }}
                />
              </div>
              <span className="kiln-figure text-[11px]" style={{ color: "var(--color-ink-2)" }}>
                {runningJob.progress}%
              </span>
              {elapsedSec !== null && (
                <span className="kiln-figure text-[11px]" style={{ color: "var(--color-muted)" }}>
                  {elapsedSec.toFixed(1)}s
                </span>
              )}
              {onCancelJob && (
                <button
                  type="button"
                  onClick={() => onCancelJob(runningJob.id)}
                  className="kiln-btn-ghost px-1.5 text-[11px]"
                  style={{ minHeight: "22px", color: "var(--color-err)" }}
                  title="Cancel running job"
                >
                  <Square className="w-2.5 h-2.5 fill-current" />
                  <span className="hidden md:inline">Cancel</span>
                </button>
              )}
            </div>
          )}
        </div>

        {/* Center: Live raw telemetry line */}
        {latestRawLine && (
          <div
            className="hidden lg:flex items-center gap-1.5 max-w-md min-w-0 text-[11px] kiln-mono"
            style={{ color: "var(--color-muted)" }}
            title={latestRawLine}
          >
            <Activity className="w-3 h-3 shrink-0 opacity-70" />
            <span className="truncate">{latestRawLine}</span>
          </div>
        )}

        {/* Right: VRAM, Queue, Failed & Activity Drawer Toggle */}
        <div className="flex items-center gap-2.5 shrink-0">
          {failedJobs.length > 0 && (
            <div className="inline-flex items-center gap-1">
              <button
                type="button"
                onClick={() => onOpenLibrary?.()}
                className="kiln-figure text-[11px] px-2 py-0.5 rounded-full cursor-pointer"
                style={{
                  backgroundColor: "color-mix(in oklab, var(--color-err) 18%, transparent)",
                  color: "var(--color-err)",
                }}
                title={latestFailed?.error || "View failed runs in Library"}
              >
                {failedJobs.length} failed
              </button>
              {latestFailed && onRetryJob && (
                <button
                  type="button"
                  onClick={() => onRetryJob(latestFailed.id)}
                  className="kiln-btn-ghost px-1.5 text-[11px]"
                  style={{ minHeight: "22px", color: "var(--color-accent)" }}
                  title={`Retry latest failed run: ${latestFailed.title}`}
                >
                  <RotateCcw className="w-3 h-3" />
                  <span className="hidden md:inline">Retry</span>
                </button>
              )}
            </div>
          )}

          {queuedCount > 0 && (
            <span
              className="kiln-figure text-[11px] px-2 py-0.5 rounded-full"
              style={{
                backgroundColor: "var(--color-paper-2)",
                color: "var(--color-ink-2)",
              }}
            >
              {queuedCount} queued
            </span>
          )}

          <span
            className="hidden sm:inline-flex items-center gap-1 text-[11px] kiln-figure"
            style={{ color: "var(--color-muted)" }}
            title={gpu?.name ?? "GPU"}
          >
            <Cpu className="w-3 h-3" />
            {vramText}
          </span>

          <button
            type="button"
            aria-expanded={drawerOpen}
            onClick={() => setDrawerOpen((v) => !v)}
            className="kiln-btn-ghost px-2 text-[11px]"
            style={{ minHeight: "24px" }}
            title="Toggle live model activity log"
          >
            <span>Activity</span>
            {drawerOpen ? <ChevronDown className="w-3 h-3" /> : <ChevronUp className="w-3 h-3" />}
          </button>
        </div>
      </footer>
    </div>
  );
}
