import { useEffect, useRef, useState } from "react";
import {
  FlipHorizontal,
  Repeat,
  SlidersHorizontal,
  Trash2,
  Volume2,
} from "lucide-react";
import type {
  Project,
  ProjectClip,
  ProjectClipPatch,
  ProjectTrack,
  ProjectTrackPatch,
} from "../../types/project";

interface MixerPanelProps {
  project: Project | null;
  selectedClip: ProjectClip | null;
  selectedTrack: ProjectTrack | null;
  onTrackPatch: (trackId: string, patch: ProjectTrackPatch) => void;
  onTrackDelete: (trackId: string) => void;
  onMasterGain: (value: number) => void;
  onClipPatch: (clipId: string, patch: ProjectClipPatch) => void;
  onClipDelete: (clipId: string) => void;
  isPlaying: boolean;
  getAnalyser: () => AnalyserNode | null;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function fmtPercent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function fmtPan(value: number): string {
  if (Math.abs(value) < 0.01) return "C";
  return value < 0 ? `L${Math.round(-value * 100)}` : `R${Math.round(value * 100)}`;
}

interface FaderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  format: (value: number) => string;
}

/**
 * Range input with a local draft; commits 300ms after the last change so a
 * slider drag results in one PATCH instead of dozens.
 */
function Fader({ label, value, min, max, step, onChange, format }: FaderProps) {
  const [draft, setDraft] = useState(value);
  const draftRef = useRef(value);
  const onChangeRef = useRef(onChange);

  useEffect(() => {
    onChangeRef.current = onChange;
  }, [onChange]);

  useEffect(() => {
    setDraft(value);
    draftRef.current = value;
  }, [value]);

  useEffect(() => {
    if (Math.abs(draft - value) < 1e-9) return;
    const timer = window.setTimeout(() => onChangeRef.current(draftRef.current), 300);
    return () => window.clearTimeout(timer);
  }, [draft, value]);

  return (
    <label className="block">
      <span className="flex items-center justify-between text-[10px] mb-0.5">
        <span style={{ color: "var(--color-muted)" }}>{label}</span>
        <span className="kiln-figure" style={{ color: "var(--color-ink-2)" }}>
          {format(draft)}
        </span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={draft}
        aria-label={label}
        onChange={(e) => {
          const next = Number(e.target.value);
          draftRef.current = next;
          setDraft(next);
        }}
        className="kiln-range w-full block"
      />
    </label>
  );
}

interface NumberFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onCommit: (value: number) => void;
}

function NumberField({ label, value, min, max, step, onCommit }: NumberFieldProps) {
  const [draft, setDraft] = useState(String(value));

  useEffect(() => {
    setDraft(String(value));
  }, [value]);

  const commit = () => {
    const parsed = Number(draft);
    if (!Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    const next = clamp(parsed, min, max);
    setDraft(String(next));
    if (Math.abs(next - value) > 1e-9) onCommit(next);
  };

  return (
    <label className="block min-w-0">
      <span className="text-[10px] block mb-0.5" style={{ color: "var(--color-muted)" }}>
        {label}
      </span>
      <input
        type="number"
        value={draft}
        min={min}
        max={max}
        step={step}
        aria-label={label}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
          if (e.key === "Escape") {
            setDraft(String(value));
            e.currentTarget.blur();
          }
        }}
        className="kiln-input w-full min-w-0 px-1.5 kiln-figure text-[11px]"
        style={{ minHeight: 26 }}
      />
    </label>
  );
}

export function MixerPanel({
  project,
  selectedClip,
  selectedTrack,
  onTrackPatch,
  onTrackDelete,
  onMasterGain,
  onClipPatch,
  onClipDelete,
  isPlaying,
  getAnalyser,
}: MixerPanelProps) {
  const tracks = project?.tracks ?? [];
  const peakBarRef = useRef<HTMLDivElement | null>(null);
  const rmsBarRef = useRef<HTMLDivElement | null>(null);

  // Master output meter: animate peak + RMS bars while the transport runs.
  useEffect(() => {
    if (!isPlaying) return;
    const analyser = getAnalyser();
    if (!analyser) return;
    const data = new Float32Array(analyser.fftSize);
    let raf = 0;
    let active = true;

    const tick = () => {
      if (!active) return;
      analyser.getFloatTimeDomainData(data);
      let peak = 0;
      let sumSquares = 0;
      for (let i = 0; i < data.length; i++) {
        const value = data[i];
        const abs = Math.abs(value);
        if (abs > peak) peak = abs;
        sumSquares += value * value;
      }
      const rms = Math.sqrt(sumSquares / data.length);
      const toPercent = (value: number) =>
        `${Math.min(100, Math.sqrt(value) * 100).toFixed(1)}%`;
      if (peakBarRef.current) peakBarRef.current.style.width = toPercent(peak);
      if (rmsBarRef.current) rmsBarRef.current.style.width = toPercent(rms);
      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => {
      active = false;
      cancelAnimationFrame(raf);
      if (peakBarRef.current) peakBarRef.current.style.width = "0%";
      if (rmsBarRef.current) rmsBarRef.current.style.width = "0%";
    };
  }, [isPlaying, getAnalyser]);

  return (
    <aside
      aria-label="Mixer and clip inspector"
      className="hidden lg:flex w-72 shrink-0 flex-col border-l kiln-seam min-h-0"
      style={{ backgroundColor: "var(--color-paper)" }}
    >
      <div
        className="h-10 px-3 flex items-center gap-2 shrink-0 border-b kiln-seam"
        style={{ color: "var(--color-muted)" }}
      >
        <SlidersHorizontal className="w-3.5 h-3.5" />
        <span className="text-[11px] font-semibold uppercase tracking-wider">Mixer</span>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto kiln-scroll p-2 space-y-2">
        {project && (
          <div className="kiln-well p-2.5 space-y-1.5">
            <div className="flex items-center gap-1.5 text-xs font-medium">
              <Volume2 className="w-3.5 h-3.5" style={{ color: "var(--color-accent)" }} />
              Master
            </div>
            <Fader
              key={`master-${project.id}`}
              label="Master gain"
              value={project.master_gain}
              min={0}
              max={2}
              step={0.01}
              onChange={onMasterGain}
              format={fmtPercent}
            />
            <div className="space-y-1 pt-0.5" role="group" aria-label="Master output meter">
              <div className="flex items-center gap-1">
                <span
                  className="text-[9px] w-2.5 kiln-figure"
                  style={{ color: "var(--color-muted)" }}
                >
                  P
                </span>
                <div
                  className="h-1 flex-1 rounded-full overflow-hidden"
                  style={{ backgroundColor: "var(--color-paper)" }}
                >
                  <div
                    ref={peakBarRef}
                    className="h-full rounded-full"
                    style={{ width: "0%", backgroundColor: "var(--color-accent)" }}
                  />
                </div>
              </div>
              <div className="flex items-center gap-1">
                <span
                  className="text-[9px] w-2.5 kiln-figure"
                  style={{ color: "var(--color-muted)" }}
                >
                  R
                </span>
                <div
                  className="h-1 flex-1 rounded-full overflow-hidden"
                  style={{ backgroundColor: "var(--color-paper)" }}
                >
                  <div
                    ref={rmsBarRef}
                    className="h-full rounded-full"
                    style={{ width: "0%", backgroundColor: "var(--color-ok)" }}
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {!project ? (
          <div className="px-1 py-2 text-xs" style={{ color: "var(--color-muted)" }}>
            Select a project to see its mixer.
          </div>
        ) : tracks.length === 0 ? (
          <div className="px-1 py-2 text-xs" style={{ color: "var(--color-muted)" }}>
            No tracks yet. Add one from the timeline toolbar.
          </div>
        ) : (
          tracks.map((track) => (
            <div
              key={track.id}
              className="kiln-well p-2.5 space-y-1.5"
              style={{ borderLeft: `3px solid ${track.color || "var(--color-accent)"}` }}
            >
              <div className="flex items-center gap-1.5">
                <span
                  className="w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: track.color || "var(--color-accent)" }}
                  aria-hidden="true"
                />
                <span className="text-xs font-medium truncate flex-1" title={track.name}>
                  {track.name}
                </span>
                <button
                  type="button"
                  aria-label={`Mute ${track.name}`}
                  aria-pressed={track.muted}
                  onClick={() => onTrackPatch(track.id, { muted: !track.muted })}
                  className="kiln-btn-ghost px-1.5 text-[10px] font-semibold"
                  style={{ minHeight: 22 }}
                >
                  M
                </button>
                <button
                  type="button"
                  aria-label={`Solo ${track.name}`}
                  aria-pressed={track.soloed}
                  onClick={() => onTrackPatch(track.id, { soloed: !track.soloed })}
                  className="kiln-btn-ghost px-1.5 text-[10px] font-semibold"
                  style={{ minHeight: 22 }}
                >
                  S
                </button>
                <button
                  type="button"
                  aria-label={`Delete ${track.name}`}
                  onClick={() => onTrackDelete(track.id)}
                  className="kiln-btn-ghost px-1"
                  style={{ minHeight: 22 }}
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>

              <Fader
                key={`${track.id}-volume`}
                label="Volume"
                value={track.volume}
                min={0}
                max={1.5}
                step={0.01}
                onChange={(value) => onTrackPatch(track.id, { volume: value })}
                format={fmtPercent}
              />
              <Fader
                key={`${track.id}-pan`}
                label="Pan"
                value={track.pan}
                min={-1}
                max={1}
                step={0.01}
                onChange={(value) => onTrackPatch(track.id, { pan: value })}
                format={fmtPan}
              />
            </div>
          ))
        )}
      </div>

      <div
        className="shrink-0 border-t kiln-seam p-2.5 space-y-2 max-h-[46%] overflow-y-auto kiln-scroll"
        style={{ backgroundColor: "var(--color-paper-2)" }}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--color-muted)" }}>
            Clip inspector
          </span>
          {selectedClip && (
            <button
              type="button"
              aria-label="Delete selected clip"
              onClick={() => onClipDelete(selectedClip.id)}
              className="kiln-btn-ghost px-1.5"
              style={{ minHeight: 22, color: "var(--color-err)" }}
            >
              <Trash2 className="w-3 h-3" />
            </button>
          )}
        </div>

        {selectedClip ? (
          <>
            <div
              className="text-[10px] kiln-mono truncate"
              style={{ color: "var(--color-muted)" }}
              title={selectedClip.source}
            >
              {selectedTrack ? `${selectedTrack.name} · ` : ""}
              {selectedClip.source.split("/").pop()}
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                aria-pressed={selectedClip.loop}
                aria-label="Loop clip"
                onClick={() =>
                  onClipPatch(selectedClip.id, { loop: !selectedClip.loop })
                }
                className="kiln-btn-ghost px-1.5 text-[10px]"
                style={{ minHeight: 22 }}
              >
                <Repeat className="w-3 h-3" /> Loop
              </button>
              <button
                type="button"
                aria-pressed={selectedClip.reverse}
                aria-label="Reverse clip"
                onClick={() =>
                  onClipPatch(selectedClip.id, { reverse: !selectedClip.reverse })
                }
                className="kiln-btn-ghost px-1.5 text-[10px]"
                style={{ minHeight: 22 }}
              >
                <FlipHorizontal className="w-3 h-3" /> Reverse
              </button>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <NumberField
                key={`${selectedClip.id}-start`}
                label="Start (s)"
                value={selectedClip.start_sec}
                min={0}
                max={36000}
                step={0.01}
                onCommit={(value) => onClipPatch(selectedClip.id, { start_sec: value })}
              />
              <NumberField
                key={`${selectedClip.id}-offset`}
                label="Offset (s)"
                value={selectedClip.offset_sec}
                min={0}
                max={36000}
                step={0.01}
                onCommit={(value) => onClipPatch(selectedClip.id, { offset_sec: value })}
              />
              <NumberField
                key={`${selectedClip.id}-duration`}
                label="Duration (s)"
                value={selectedClip.duration_sec}
                min={0.05}
                max={36000}
                step={0.01}
                onCommit={(value) => onClipPatch(selectedClip.id, { duration_sec: value })}
              />
              <NumberField
                key={`${selectedClip.id}-gain`}
                label="Gain"
                value={selectedClip.gain}
                min={0}
                max={4}
                step={0.01}
                onCommit={(value) => onClipPatch(selectedClip.id, { gain: value })}
              />
              <NumberField
                key={`${selectedClip.id}-pitch`}
                label="Pitch (st)"
                value={selectedClip.pitch_semitones ?? 0}
                min={-24}
                max={24}
                step={1}
                onCommit={(value) =>
                  onClipPatch(selectedClip.id, { pitch_semitones: value })
                }
              />
              <NumberField
                key={`${selectedClip.id}-fadein`}
                label="Fade in (s)"
                value={selectedClip.fade_in}
                min={0}
                max={3600}
                step={0.01}
                onCommit={(value) => onClipPatch(selectedClip.id, { fade_in: value })}
              />
              <NumberField
                key={`${selectedClip.id}-fadeout`}
                label="Fade out (s)"
                value={selectedClip.fade_out}
                min={0}
                max={3600}
                step={0.01}
                onCommit={(value) => onClipPatch(selectedClip.id, { fade_out: value })}
              />
            </div>
          </>
        ) : (
          <div
            className="text-[11px] leading-relaxed"
            style={{ color: "var(--color-muted)" }}
          >
            Select a clip in the timeline to edit gain, fades and timing.
          </div>
        )}
      </div>
    </aside>
  );
}
