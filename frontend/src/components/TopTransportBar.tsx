import {
  Download,
  Music2,
  PanelLeft,
  PanelRight,
  Pause,
  Play,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { SystemStatus, Track } from "../types/studio";
import type { WorkspaceMode } from "../lib/storage";

interface TopTransportBarProps {
  status: SystemStatus | null;
  track: Track | null;
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  activeQueueCount: number;
  leftRailOpen: boolean;
  rightDrawerOpen: boolean;
  workspace: WorkspaceMode;
  onWorkspaceChange: (workspace: WorkspaceMode) => void;
  onToggleLeftRail: () => void;
  onToggleRightDrawer: () => void;
  onTogglePlay: () => void;
  onSeek: (sec: number) => void;
  onVolumeChange: (v: number) => void;
  onOpenModels: () => void;
}

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function TopTransportBar({
  status,
  track,
  isPlaying,
  currentTime,
  duration,
  volume,
  activeQueueCount,
  leftRailOpen,
  rightDrawerOpen,
  workspace,
  onWorkspaceChange,
  onToggleLeftRail,
  onToggleRightDrawer,
  onTogglePlay,
  onSeek,
  onVolumeChange,
  onOpenModels,
}: TopTransportBarProps) {
  const total = duration > 0 ? duration : track?.duration || 0;
  const ready = Boolean(status?.ready);
  const studio = workspace === "studio";

  return (
    <header
      className="h-14 shrink-0 border-b kiln-seam px-3 sm:px-4 flex items-center justify-between gap-3"
      style={{ backgroundColor: "var(--color-paper)" }}
    >
      {/* Left: Inspector toggle + Wordmark + Workspace switch */}
      <div className="flex items-center gap-2.5 shrink-0">
        {!studio && (
          <button
            type="button"
            onClick={onToggleRightDrawer}
            aria-pressed={rightDrawerOpen}
            aria-label="Toggle parameters drawer"
            title="Toggle parameters, logs & models"
            className="kiln-btn-ghost px-2.5"
          >
            <PanelLeft className="w-4 h-4" />
            <span className="hidden sm:inline">Controls</span>
          </button>
        )}

        <div className="flex items-baseline gap-2 pl-1">
          <span className="kiln-display text-lg">DK Studio</span>
        </div>

        <div
          role="group"
          aria-label="Workspace"
          className="flex items-center gap-0.5 p-0.5 rounded-full shrink-0"
          style={{ backgroundColor: "var(--color-paper-2)" }}
        >
          <button
            type="button"
            aria-pressed={workspace === "compose"}
            onClick={() => onWorkspaceChange("compose")}
            className="kiln-btn-ghost px-2 text-[11px]"
            style={{ minHeight: 24 }}
          >
            Compose
          </button>
          <button
            type="button"
            aria-pressed={workspace === "studio"}
            onClick={() => onWorkspaceChange("studio")}
            className="kiln-btn-ghost px-2 text-[11px]"
            style={{ minHeight: 24 }}
          >
            Studio
          </button>
        </div>
      </div>

      {/* Center: Integrated Transport */}
      <div className="flex-1 max-w-2xl flex items-center gap-2.5 min-w-0">
        {studio ? (
          <span className="text-xs truncate" style={{ color: "var(--color-muted)" }}>
            Studio workspace · arrange, mix and export your project
          </span>
        ) : (
          <>
        <button
          type="button"
          disabled={!track}
          onClick={onTogglePlay}
          aria-label={isPlaying ? "Pause" : "Play"}
          className="kiln-btn-ember shrink-0"
          style={{ minHeight: "34px", width: "34px", padding: 0 }}
        >
          {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
        </button>

        {track ? (
          <>
            {track.cover_url ? (
              <img
                src={track.cover_url}
                alt=""
                width={32}
                height={32}
                className="w-8 h-8 rounded-lg object-cover shrink-0 hidden sm:block"
              />
            ) : (
              <div
                className="w-8 h-8 rounded-lg hidden sm:flex items-center justify-center shrink-0"
                style={{ backgroundColor: "var(--color-paper-2)", color: "var(--color-muted)" }}
              >
                <Music2 className="w-3.5 h-3.5" />
              </div>
            )}

            <div className="min-w-0 max-w-[160px] hidden sm:block">
              <div className="text-xs font-medium truncate">{track.title}</div>
              <div className="text-[11px] truncate" style={{ color: "var(--color-muted)" }}>
                {track.style || `${track.sample_rate} Hz`}
              </div>
            </div>

            <span
              className="kiln-figure text-xs w-9 text-right shrink-0"
              style={{ color: "var(--color-ink-2)" }}
            >
              {fmtTime(currentTime)}
            </span>

            <input
              type="range"
              min={0}
              max={total > 0 ? total : 1}
              step={0.1}
              value={Math.min(currentTime, total || 1)}
              onChange={(e) => onSeek(parseFloat(e.target.value))}
              aria-label="Playback position"
              className="kiln-range flex-1 min-w-[70px]"
            />

            <span
              className="kiln-figure text-xs w-9 shrink-0"
              style={{ color: "var(--color-muted)" }}
            >
              {fmtTime(total)}
            </span>

            <div className="hidden md:flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onVolumeChange(volume > 0 ? 0 : 0.9)}
                aria-label={volume === 0 ? "Unmute" : "Mute"}
                className="kiln-btn-ghost px-2"
                style={{ minHeight: "30px" }}
              >
                {volume === 0 ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
              </button>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={volume}
                onChange={(e) => onVolumeChange(parseFloat(e.target.value))}
                aria-label="Volume"
                className="kiln-range w-16"
              />
            </div>

            <a
              href={track.url}
              download={track.filename}
              aria-label="Download WAV"
              title="Download WAV"
              className="kiln-btn-ghost px-2 shrink-0"
              style={{ minHeight: "30px" }}
            >
              <Download className="w-3.5 h-3.5" />
            </a>
          </>
        ) : (
          <span className="text-xs truncate" style={{ color: "var(--color-muted)" }}>
            Select or generate a track to load transport
          </span>
        )}
          </>
        )}
      </div>

      {/* Right: Queue & Hardware Status + Tracks Toggle */}
      <div className="flex items-center gap-2 shrink-0">
        {activeQueueCount > 0 && (
          <span
            className="text-xs font-medium px-2.5 py-1 rounded-full"
            style={{ backgroundColor: "var(--color-accent)", color: "var(--color-accent-ink)" }}
          >
            {activeQueueCount} queued
          </span>
        )}

        <button
          type="button"
          onClick={onOpenModels}
          className="kiln-btn-ghost px-3 hidden lg:inline-flex text-xs"
          title="Open Models & GPU manager"
        >
          <span style={{ color: ready ? "var(--color-ok)" : "var(--color-muted)" }}>
            {ready ? "Ready" : "Booting"}
          </span>
          <span style={{ color: "var(--color-ink-2)" }}>
            {status?.gpu?.name?.replace("NVIDIA GeForce ", "") ?? "RTX 5080"}
          </span>
        </button>

        {!studio && (
          <button
            type="button"
            onClick={onToggleLeftRail}
            aria-pressed={leftRailOpen}
            aria-label="Toggle track library"
            title="Toggle tracks & queue"
            className="kiln-btn-ghost px-2.5"
          >
            <span className="hidden sm:inline">Library</span>
            <PanelRight className="w-4 h-4" />
          </button>
        )}
      </div>
    </header>
  );
}
