import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, PointerEvent as ReactPointerEvent } from "react";
import {
  AudioLines,
  Download,
  ListMusic,
  Loader2,
  Pause,
  Play,
  Plus,
  Scissors,
  Square,
  Trash2,
  Upload,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api } from "../../api/client";
import { projectEnd, type Project, type ProjectClip, type ProjectClipPatch, type ProjectExportResult, type ProjectTrack } from "../../types/project";
import { getWaveformPeaks } from "../../lib/waveform";
import type { SynthNote } from "../../lib/synth";
import type { Track } from "../../types/studio";

const HEADER_W = 136;
const LANE_H = 64;
const RULER_H = 28;
const MIN_PX_PER_SEC = 12;
const MAX_PX_PER_SEC = 480;
const DEFAULT_PX_PER_SEC = 60;
const SNAP_SEC = 0.25;
const MIN_CLIP_SEC = 0.25;
const TICK_STEPS = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];

interface TimelineProps {
  project: Project | null;
  loading: boolean;
  busy: boolean;
  selectedClipId: string | null;
  selectedTrackId: string | null;
  playhead: number;
  isPlaying: boolean;
  isBuffering: boolean;
  exporting: boolean;
  exportResult: ProjectExportResult | null;
  onSelectClip: (clipId: string | null) => void;
  onSelectTrack: (trackId: string) => void;
  onTogglePlay: () => void;
  onStop: () => void;
  onSeek: (sec: number) => void;
  onAddTrack: () => void;
  onAddMidiTrack: () => void;
  onImportTrack: (trackId: string, trackName?: string) => Promise<boolean>;
  onUploadAudio: (file: File) => void;
  onDeleteClip: (clipId: string) => void;
  onSplitClip: (clipId: string, atSec: number) => void;
  onUpdateClip: (clipId: string, patch: ProjectClipPatch) => void;
  onExport: () => void;
  onError: (message: string) => void;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function snap(sec: number): number {
  return Math.round(sec / SNAP_SEC) * SNAP_SEC;
}

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function fmtClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function tickLabel(sec: number, step: number): string {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  if (step < 1) return `${m}:${s.toFixed(2).padStart(5, "0")}`;
  return `${m}:${Math.floor(s).toString().padStart(2, "0")}`;
}

interface ClipWaveformProps {
  source: string;
  width: number;
  height: number;
  color: string;
  onError: (message: string) => void;
}

/** Canvas min/max peaks for one clip. Width is quantized so drags don't
 *  recompute peaks on every pointer move. */
const ClipWaveform = memo(function ClipWaveform({
  source,
  width,
  height,
  color,
  onError,
}: ClipWaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const reportedRef = useRef(false);
  const [failed, setFailed] = useState(false);
  const buckets = Math.max(8, Math.min(2048, Math.ceil(width / 64) * 64));

  useEffect(() => {
    reportedRef.current = false;
  }, [source]);

  useEffect(() => {
    let cancelled = false;
    setFailed(false);

    getWaveformPeaks(source, buckets)
      .then((peaks) => {
        if (cancelled) return;
        const canvas = canvasRef.current;
        if (!canvas) return;
        canvas.width = peaks.min.length;
        canvas.height = Math.max(8, Math.round(height));
        const g = canvas.getContext("2d");
        if (!g) return;
        g.clearRect(0, 0, canvas.width, canvas.height);
        g.fillStyle = color;
        const mid = canvas.height / 2;
        for (let i = 0; i < peaks.min.length; i++) {
          const top = mid - peaks.max[i] * mid;
          const bottom = mid - peaks.min[i] * mid;
          g.fillRect(i, top, 1, Math.max(1, bottom - top));
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setFailed(true);
        if (!reportedRef.current) {
          reportedRef.current = true;
          onError(err instanceof Error ? err.message : "Waveform unavailable");
        }
      });

    return () => {
      cancelled = true;
    };
  }, [source, buckets, height, color, onError]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 w-full h-full"
      style={{ opacity: failed ? 0.18 : 0.9 }}
    />
  );
});

type DragMode = "move" | "trim-left" | "trim-right";

/** Read-only note blocks for a MIDI lane (pitch mapped into the lane height). */
function MidiNoteBlocks({
  notes,
  pxPerSec,
  color,
}: {
  notes: SynthNote[];
  pxPerSec: number;
  color: string;
}) {
  if (notes.length === 0) {
    return (
      <div
        className="absolute inset-0 flex items-center px-3 text-[10px] pointer-events-none"
        style={{ color: "var(--color-muted)" }}
      >
        MIDI track · open the piano roll to add notes
      </div>
    );
  }

  let minMidi = 127;
  let maxMidi = 0;
  for (const note of notes) {
    minMidi = Math.min(minMidi, note.midi);
    maxMidi = Math.max(maxMidi, note.midi);
  }
  const low = minMidi - 2;
  const span = Math.max(12, maxMidi - minMidi + 4);
  const high = low + span;
  const usable = LANE_H - 12;
  const rowH = Math.max(3, Math.min(10, usable / span));

  return (
    <>
      {notes.map((note, index) => {
        const top = 4 + ((high - note.midi) / span) * Math.max(0, usable - rowH);
        return (
          <div
            key={`${note.id}-${index}`}
            aria-hidden="true"
            className="absolute rounded-[3px] pointer-events-none"
            style={{
              left: note.start * pxPerSec,
              width: Math.max(4, note.duration * pxPerSec),
              top,
              height: rowH,
              backgroundColor: color,
              opacity: 0.35 + Math.min(0.6, Math.max(0, note.velocity) * 0.65),
            }}
          />
        );
      })}
    </>
  );
}

interface DragState {
  mode: DragMode;
  clipId: string;
  startX: number;
  startY: number;
  origStart: number;
  origOffset: number;
  origDuration: number;
  origTrackId: string;
  origTrackIndex: number;
  previewStart: number;
  previewOffset: number;
  previewDuration: number;
  previewTrackId: string;
  moved: boolean;
}

export function Timeline({
  project,
  loading,
  busy,
  selectedClipId,
  selectedTrackId,
  playhead,
  isPlaying,
  isBuffering,
  exporting,
  exportResult,
  onSelectClip,
  onSelectTrack,
  onTogglePlay,
  onStop,
  onSeek,
  onAddTrack,
  onAddMidiTrack,
  onImportTrack,
  onUploadAudio,
  onDeleteClip,
  onSplitClip,
  onUpdateClip,
  onExport,
  onError,
}: TimelineProps) {
  const [pxPerSec, setPxPerSec] = useState(DEFAULT_PX_PER_SEC);
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [libraryTracks, setLibraryTracks] = useState<Track[] | null>(null);
  const [libraryLoading, setLibraryLoading] = useState(false);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const dragRef = useRef<DragState | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);

  const tracks = useMemo(() => project?.tracks ?? [], [project]);
  const clipById = useMemo(() => {
    const map = new Map<string, ProjectClip>();
    for (const track of tracks) for (const clip of track.clips) map.set(clip.id, clip);
    return map;
  }, [tracks]);

  const projectLength = project ? projectEnd(project) : 0;
  const contentSeconds = Math.max(30, projectLength + 8, project?.duration ?? 0);
  const contentWidth = contentSeconds * pxPerSec;
  const displayPlayhead = clamp(playhead, 0, contentSeconds);

  let tickStep = TICK_STEPS.find((step) => step * pxPerSec >= 64) ?? 600;
  while (contentSeconds / tickStep > 1500) tickStep *= 2;
  const ticks = useMemo(() => {
    const count = Math.ceil(contentSeconds / tickStep);
    return Array.from({ length: count + 1 }, (_, i) => i * tickStep);
  }, [contentSeconds, tickStep]);

  useEffect(() => {
    if (!libraryOpen || libraryTracks !== null) return;
    let cancelled = false;
    setLibraryLoading(true);
    setLibraryError(null);
    api
      .listTracks()
      .then((list) => {
        if (!cancelled) setLibraryTracks(list);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : "Could not load library tracks";
        setLibraryError(message);
        onError(message);
      })
      .finally(() => {
        if (!cancelled) setLibraryLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [libraryOpen, libraryTracks, onError]);

  // Global pointer handlers for clip move / trim drags.
  useEffect(() => {
    const handleMove = (e: PointerEvent) => {
      const d = dragRef.current;
      if (!d) return;
      const dx = e.clientX - d.startX;
      const dy = e.clientY - d.startY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) d.moved = true;

      if (d.mode === "move") {
        d.previewStart = Math.max(0, snap(d.origStart + dx / pxPerSec));
        const index = clamp(
          d.origTrackIndex + Math.round(dy / LANE_H),
          0,
          Math.max(0, tracks.length - 1),
        );
        const candidate = tracks[index];
        // Audio clips only land on audio tracks; MIDI lanes render notes.
        d.previewTrackId =
          candidate && candidate.kind !== "midi" ? candidate.id : d.origTrackId;
      } else if (d.mode === "trim-left") {
        const maxDelta = d.origDuration - MIN_CLIP_SEC;
        const raw = clamp(dx / pxPerSec, -d.origOffset, maxDelta);
        const snappedStart = Math.max(0, snap(d.origStart + raw));
        const delta = clamp(snappedStart - d.origStart, -d.origOffset, maxDelta);
        d.previewStart = d.origStart + delta;
        d.previewOffset = d.origOffset + delta;
        d.previewDuration = d.origDuration - delta;
      } else {
        const snappedEnd = Math.max(
          d.origStart + MIN_CLIP_SEC,
          snap(d.origStart + d.origDuration + dx / pxPerSec),
        );
        d.previewDuration = snappedEnd - d.origStart;
      }
      setDrag({ ...d });
    };

    const handleUp = () => {
      const d = dragRef.current;
      if (!d) return;
      dragRef.current = null;
      setDrag(null);
      if (!d.moved) return;

      if (d.mode === "move") {
        const patch: ProjectClipPatch = {};
        if (Math.abs(d.previewStart - d.origStart) > 1e-6) {
          patch.start_sec = round3(d.previewStart);
        }
        if (d.previewTrackId !== d.origTrackId) patch.track_id = d.previewTrackId;
        if (Object.keys(patch).length > 0) onUpdateClip(d.clipId, patch);
      } else if (d.mode === "trim-left") {
        onUpdateClip(d.clipId, {
          start_sec: round3(d.previewStart),
          offset_sec: round3(d.previewOffset),
          duration_sec: round3(d.previewDuration),
        });
      } else {
        onUpdateClip(d.clipId, { duration_sec: round3(d.previewDuration) });
      }
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [pxPerSec, tracks, onUpdateClip]);

  const beginDrag = (
    e: ReactPointerEvent<HTMLElement>,
    clip: ProjectClip,
    trackIndex: number,
    mode: DragMode,
  ) => {
    if (e.button !== 0 || dragRef.current) return;
    e.preventDefault();
    e.stopPropagation();
    onSelectClip(clip.id);
    const state: DragState = {
      mode,
      clipId: clip.id,
      startX: e.clientX,
      startY: e.clientY,
      origStart: clip.start_sec,
      origOffset: clip.offset_sec,
      origDuration: clip.duration_sec,
      origTrackId: clip.track_id,
      origTrackIndex: trackIndex,
      previewStart: clip.start_sec,
      previewOffset: clip.offset_sec,
      previewDuration: clip.duration_sec,
      previewTrackId: clip.track_id,
      moved: false,
    };
    dragRef.current = state;
    setDrag(state);
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) onUploadAudio(file);
  };

  const renderClip = (
    clip: ProjectClip,
    track: ProjectTrack,
    trackIndex: number,
    preview: boolean,
  ) => {
    const left = clip.start_sec * pxPerSec;
    const width = Math.max(MIN_CLIP_SEC * pxPerSec, clip.duration_sec * pxPerSec);
    const selected = clip.id === selectedClipId && !preview;
    const color = track.color || "var(--color-accent)";
    const name = clip.source.split("/").pop() || "clip";

    return (
      <div
        key={preview ? `preview-${clip.id}` : clip.id}
        role="button"
        tabIndex={preview ? -1 : 0}
        aria-label={`Clip ${name} on ${track.name}`}
        aria-pressed={selected}
        onPointerDown={(e) => beginDrag(e, clip, trackIndex, "move")}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onSelectClip(clip.id);
          }
        }}
        className="absolute top-1 bottom-1 rounded-md overflow-hidden select-none focus-visible:outline-2 focus-visible:outline-offset-2"
        style={{
          left,
          width,
          outlineColor: "var(--color-focus)",
          backgroundColor: `color-mix(in oklab, ${color} 24%, var(--color-paper-2))`,
          boxShadow: selected
            ? "inset 0 0 0 1.5px var(--color-accent), 0 2px 10px rgba(0,0,0,0.35)"
            : "inset 0 0 0 1px rgba(255,255,255,0.07)",
          cursor: drag?.clipId === clip.id ? "grabbing" : "grab",
          opacity: preview ? 0.9 : 1,
          zIndex: preview ? 15 : selected ? 12 : 5,
          touchAction: "none",
        }}
      >
        <ClipWaveform source={clip.source} width={width} height={LANE_H - 8} color={color} onError={onError} />
        <div
          className="absolute inset-x-0 top-0 px-1.5 py-0.5 text-[10px] leading-tight truncate pointer-events-none"
          style={{ backgroundColor: "rgba(0,0,0,0.35)", color: "var(--color-ink)" }}
        >
          {name}
        </div>
        {!preview && (
          <>
            <div
              className="absolute left-0 top-0 bottom-0 w-2 cursor-ew-resize"
              style={{ backgroundColor: "rgba(255,255,255,0.08)" }}
              onPointerDown={(e) => beginDrag(e, clip, trackIndex, "trim-left")}
              aria-hidden="true"
            />
            <div
              className="absolute right-0 top-0 bottom-0 w-2 cursor-ew-resize"
              style={{ backgroundColor: "rgba(255,255,255,0.08)" }}
              onPointerDown={(e) => beginDrag(e, clip, trackIndex, "trim-right")}
              aria-hidden="true"
            />
          </>
        )}
      </div>
    );
  };

  return (
    <section
      aria-label="Timeline"
      className="flex-1 min-w-0 flex flex-col min-h-0"
      style={{ backgroundColor: "var(--color-paper)" }}
    >
      <div
        className="shrink-0 flex items-center gap-1.5 px-2 py-1.5 border-b kiln-seam flex-wrap"
        style={{ backgroundColor: "var(--color-paper)" }}
      >
        <button
          type="button"
          onClick={onTogglePlay}
          disabled={!project || isBuffering}
          aria-label={isPlaying ? "Pause" : "Play"}
          className="kiln-btn-ember"
          style={{ minHeight: 28, width: 28, padding: 0 }}
        >
          {isBuffering ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : isPlaying ? (
            <Pause className="w-3.5 h-3.5" />
          ) : (
            <Play className="w-3.5 h-3.5 ml-0.5" />
          )}
        </button>
        <button
          type="button"
          onClick={onStop}
          disabled={!project}
          aria-label="Stop"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <Square className="w-3 h-3" />
        </button>

        <span
          className="kiln-figure text-[11px] tabular-nums px-1 whitespace-nowrap"
          style={{ color: "var(--color-ink-2)" }}
          aria-live="off"
        >
          {fmtClock(playhead)}{" "}
          <span style={{ color: "var(--color-muted)" }}>/ {fmtClock(projectLength)}</span>
        </span>

        {project && (
          <span
            className="hidden xl:inline-flex items-center gap-1.5 text-[11px] min-w-0 mr-1"
            style={{ color: "var(--color-muted)" }}
          >
            <span className="truncate max-w-[150px]" style={{ color: "var(--color-ink-2)" }}>
              {project.name}
            </span>
            <span className="kiln-figure">{project.bpm} BPM</span>
          </span>
        )}

        <span
          className="w-px h-5 mx-0.5"
          style={{ backgroundColor: "var(--color-rule)" }}
          aria-hidden="true"
        />

        <button
          type="button"
          onClick={onAddTrack}
          disabled={!project}
          aria-label="Add track"
          title="Add track"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <Plus className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={onAddMidiTrack}
          disabled={!project}
          aria-label="Add MIDI track"
          title="Add MIDI track"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <AudioLines className="w-3.5 h-3.5" />
        </button>

        <div className="relative">
          <button
            type="button"
            onClick={() => setLibraryOpen((v) => !v)}
            disabled={!project}
            aria-label="Import library track"
            aria-expanded={libraryOpen}
            title="Import library track"
            className="kiln-btn-ghost px-1.5"
            style={{ minHeight: 28 }}
          >
            <ListMusic className="w-3.5 h-3.5" />
          </button>
          {libraryOpen && (
            <div
              className="absolute z-50 mt-1 left-0 w-72 kiln-well p-2 space-y-1"
              style={{ backgroundColor: "var(--color-paper-2)" }}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium">Library tracks</span>
                <button
                  type="button"
                  aria-label="Close track picker"
                  onClick={() => setLibraryOpen(false)}
                  className="kiln-btn-ghost px-1"
                  style={{ minHeight: 20 }}
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
              {libraryLoading ? (
                <div
                  className="flex items-center gap-1.5 px-1 py-2 text-[11px]"
                  style={{ color: "var(--color-muted)" }}
                >
                  <Loader2 className="w-3 h-3 animate-spin" /> Loading…
                </div>
              ) : libraryError ? (
                <div className="px-1 py-2 text-[11px]" style={{ color: "var(--color-err)" }}>
                  {libraryError}
                </div>
              ) : !libraryTracks || libraryTracks.length === 0 ? (
                <div className="px-1 py-2 text-[11px]" style={{ color: "var(--color-muted)" }}>
                  No generated tracks yet.
                </div>
              ) : (
                <div className="max-h-56 overflow-y-auto kiln-scroll space-y-0.5">
                  {libraryTracks.map((track) => (
                    <button
                      key={track.id}
                      type="button"
                      onClick={() => {
                        void onImportTrack(track.id, track.title)
                          .then((ok) => {
                            if (ok) setLibraryOpen(false);
                          })
                          .catch((err: unknown) => {
                            onError(err instanceof Error ? err.message : "Import failed");
                          });
                      }}
                      className="w-full text-left px-1.5 py-1 rounded-md hover:bg-white/5"
                    >
                      <div className="text-[11px] truncate">{track.title || track.filename}</div>
                      <div className="text-[10px] kiln-figure" style={{ color: "var(--color-muted)" }}>
                        {track.family} · {fmtClock(track.duration)}
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={!project}
          aria-label="Upload audio clip"
          title="Upload audio clip"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <Upload className="w-3.5 h-3.5" />
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="audio/*"
          className="hidden"
          aria-label="Upload audio file"
          onChange={handleFileChange}
        />

        <button
          type="button"
          onClick={() => {
            if (selectedClipId) onSplitClip(selectedClipId, playhead);
          }}
          disabled={!selectedClipId}
          aria-label="Split selected clip at playhead"
          title="Split selected clip at playhead"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <Scissors className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => {
            if (selectedClipId) onDeleteClip(selectedClipId);
          }}
          disabled={!selectedClipId}
          aria-label="Delete selected clip"
          title="Delete selected clip"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <Trash2 className="w-3.5 h-3.5" />
        </button>

        {busy && (
          <Loader2
            className="w-3 h-3 animate-spin"
            style={{ color: "var(--color-muted)" }}
            aria-label="Saving changes"
          />
        )}

        <span className="flex-1" />

        <span
          className="hidden sm:inline kiln-figure text-[10px]"
          style={{ color: "var(--color-muted)" }}
          aria-hidden="true"
        >
          {Math.round(pxPerSec)} px/s
        </span>
        <button
          type="button"
          onClick={() => setPxPerSec((v) => clamp(v / 1.5, MIN_PX_PER_SEC, MAX_PX_PER_SEC))}
          aria-label="Zoom out timeline"
          title="Zoom out"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <ZoomOut className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => setPxPerSec((v) => clamp(v * 1.5, MIN_PX_PER_SEC, MAX_PX_PER_SEC))}
          aria-label="Zoom in timeline"
          title="Zoom in"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          <ZoomIn className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={onExport}
          disabled={!project || exporting}
          aria-label="Export project mix"
          title="Export project mix"
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 28 }}
        >
          {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
        </button>
        {exportResult && (
          <a
            href={exportResult.url}
            download={exportResult.filename}
            className="kiln-btn-ghost px-2 text-[11px] max-w-[180px]"
            style={{ minHeight: 28, color: "var(--color-accent)" }}
            title={`Download ${exportResult.filename} (${exportResult.size_mb.toFixed(1)} MB)`}
          >
            <Download className="w-3 h-3 shrink-0" />
            <span className="truncate">{exportResult.filename}</span>
          </a>
        )}
      </div>

      {!project ? (
        <div className="flex-1 flex items-center justify-center p-6">
          <div className="kiln-well max-w-sm w-full p-6 text-center">
            {loading ? (
              <>
                <Loader2
                  className="w-5 h-5 mx-auto mb-2 animate-spin"
                  style={{ color: "var(--color-accent)" }}
                />
                <div className="kiln-display text-base mb-1">Loading project…</div>
              </>
            ) : (
              <>
                <ListMusic
                  className="w-5 h-5 mx-auto mb-2"
                  style={{ color: "var(--color-muted)" }}
                />
                <div className="kiln-display text-base mb-1">No project selected</div>
                <p className="text-xs" style={{ color: "var(--color-muted)" }}>
                  Create or select a project in the library rail to start arranging clips.
                </p>
              </>
            )}
          </div>
        </div>
      ) : (
        <div className="flex-1 min-h-0 overflow-auto kiln-scroll">
          <div className="relative" style={{ width: HEADER_W + contentWidth }}>
            {/* Ruler */}
            <div
              className="flex sticky top-0 z-30"
              style={{
                height: RULER_H,
                backgroundColor: "var(--color-paper)",
                boxShadow: "0 1px 0 var(--color-rule)",
              }}
            >
              <div
                className="sticky left-0 z-40 shrink-0 border-r kiln-seam"
                style={{ width: HEADER_W, backgroundColor: "var(--color-paper)" }}
              />
              <div
                role="slider"
                tabIndex={0}
                aria-label="Playhead position"
                aria-valuemin={0}
                aria-valuemax={Math.round(contentSeconds)}
                aria-valuenow={Math.round(displayPlayhead)}
                className="relative shrink-0 cursor-pointer focus-visible:outline-2"
                style={{ width: contentWidth, outlineColor: "var(--color-focus)" }}
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  onSeek(Math.max(0, (e.clientX - rect.left) / pxPerSec));
                }}
                onKeyDown={(e) => {
                  if (e.key === "ArrowLeft") {
                    e.preventDefault();
                    onSeek(Math.max(0, playhead - 1));
                  } else if (e.key === "ArrowRight") {
                    e.preventDefault();
                    onSeek(playhead + 1);
                  } else if (e.key === "Home") {
                    e.preventDefault();
                    onSeek(0);
                  } else if (e.key === "End") {
                    e.preventDefault();
                    onSeek(projectLength);
                  }
                }}
              >
                {ticks.map((tick) => (
                  <div key={tick} className="absolute top-0 bottom-0" style={{ left: tick * pxPerSec }}>
                    <div
                      className="absolute top-1 bottom-2 w-px"
                      style={{ backgroundColor: "rgba(255,255,255,0.09)" }}
                    />
                    <span
                      className="absolute bottom-0.5 left-1 text-[9px] kiln-figure whitespace-nowrap"
                      style={{ color: "var(--color-muted)" }}
                    >
                      {tickLabel(tick, tickStep)}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Lanes */}
            {tracks.map((track, index) => (
              <div key={track.id} className="flex border-b kiln-seam" style={{ height: LANE_H }}>
                <button
                  type="button"
                  onClick={() => onSelectTrack(track.id)}
                  aria-pressed={selectedTrackId === track.id}
                  aria-label={`Select track ${track.name}`}
                  className="sticky left-0 z-20 shrink-0 flex items-center gap-2 px-2 border-r kiln-seam text-left"
                  style={{
                    width: HEADER_W,
                    backgroundColor:
                      selectedTrackId === track.id
                        ? "var(--color-paper-3)"
                        : "var(--color-paper-2)",
                    boxShadow:
                      selectedTrackId === track.id
                        ? "inset 2px 0 0 var(--color-accent)"
                        : undefined,
                  }}
                >
                  <span
                    className="w-2 h-8 rounded-full shrink-0"
                    style={{ backgroundColor: track.color || "var(--color-accent)" }}
                    aria-hidden="true"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="text-[11px] font-medium truncate" title={track.name}>
                      {track.name}
                    </div>
                    <div
                      className="text-[10px] kiln-figure flex items-center gap-1 flex-wrap"
                      style={{ color: "var(--color-muted)" }}
                    >
                      <span>{track.clips.length} clips</span>
                      {track.kind === "midi" && <span>{track.notes?.length ?? 0} notes</span>}
                      {(track.effects?.length ?? 0) > 0 && <span>{track.effects.length} fx</span>}
                      {track.muted && <span style={{ color: "var(--color-err)" }}>M</span>}
                      {track.soloed && <span style={{ color: "var(--color-accent)" }}>S</span>}
                    </div>
                  </div>
                </button>
                <div
                  className="relative shrink-0"
                  onPointerDown={() => onSelectClip(null)}
                  onClick={() => onSelectTrack(track.id)}
                  style={{
                    width: contentWidth,
                    backgroundColor: index % 2 === 0 ? "transparent" : "rgba(255,255,255,0.012)",
                    backgroundImage:
                      "linear-gradient(to right, rgba(255,255,255,0.05) 1px, transparent 1px)",
                    backgroundSize: `${tickStep * pxPerSec}px 100%`,
                  }}
                >
                  {track.kind === "midi" ? (
                    <MidiNoteBlocks
                      notes={track.notes ?? []}
                      pxPerSec={pxPerSec}
                      color={track.color || "var(--color-accent)"}
                    />
                  ) : (
                    <>
                      {track.clips
                        .filter((clip) => clip.id !== drag?.clipId)
                        .map((clip) => renderClip(clip, track, index, false))}
                      {drag &&
                        drag.previewTrackId === track.id &&
                        (() => {
                          const original = clipById.get(drag.clipId);
                          if (!original) return null;
                          return renderClip(
                            {
                              ...original,
                              start_sec: drag.previewStart,
                              offset_sec: drag.previewOffset,
                              duration_sec: drag.previewDuration,
                            },
                            track,
                            index,
                            true,
                          );
                        })()}
                    </>
                  )}
                </div>
              </div>
            ))}

            {tracks.length === 0 && (
              <div className="flex" style={{ minHeight: 96 }}>
                <div
                  className="sticky left-0 z-20 shrink-0 border-r kiln-seam"
                  style={{ width: HEADER_W, backgroundColor: "var(--color-paper-2)" }}
                />
                <div
                  className="flex items-center px-4 text-xs"
                  style={{ color: "var(--color-muted)" }}
                >
                  No tracks yet. Use “Add track” or import a generated track from the library.
                </div>
              </div>
            )}

            <div style={{ height: 24 }} />

            {/* Playhead */}
            <div
              className="absolute top-0 bottom-0 pointer-events-none z-30"
              style={{ left: HEADER_W + displayPlayhead * pxPerSec, width: 2 }}
              aria-hidden="true"
            >
              <div
                className="absolute top-0"
                style={{
                  borderLeft: "5px solid transparent",
                  borderRight: "5px solid transparent",
                  borderTop: "7px solid var(--color-accent)",
                  transform: "translateX(-4px)",
                }}
              />
              <div
                className="absolute top-0 bottom-0 left-0 w-0.5"
                style={{ backgroundColor: "var(--color-accent)", opacity: 0.9 }}
              />
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
