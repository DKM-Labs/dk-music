import { useEffect, useRef, useState } from "react";
import type {
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
} from "react";
import { midiToFrequency, noteName, type SynthNote } from "../../lib/synth";

const MIN_MIDI = 60; // C4
const MAX_MIDI = 84; // C6
const ROW_H = 14;
const KEY_W = 52;
const RULER_H = 22;
const DEFAULT_PX_PER_SECOND = 96;
const SNAP_BEATS = 0.25;
const MIN_DURATION_BEATS = 0.25;
const DEFAULT_VELOCITY = 0.8;
const BLACK_PITCH_CLASSES = new Set([1, 3, 6, 8, 10]);
const ROW_MIDIS = Array.from({ length: MAX_MIDI - MIN_MIDI + 1 }, (_, index) => MAX_MIDI - index);
const ROWS = ROW_MIDIS.length;

export interface PianoRollProps {
  notes: SynthNote[];
  onChange: (notes: SynthNote[]) => void;
  durationSec: number;
  bpm: number;
  pxPerSecond?: number;
  playheadSec?: number;
  onSeek?: (sec: number) => void;
  className?: string;
}

type DragMode = "move" | "resize";

interface DragState {
  mode: DragMode;
  noteId: string;
  pointerId: number;
  startX: number;
  startY: number;
  origStart: number;
  origMidi: number;
  origDuration: number;
  previewStart: number;
  previewMidi: number;
  previewDuration: number;
  lastPreviewMidi: number;
  moved: boolean;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

function isBlackKey(midi: number): boolean {
  return BLACK_PITCH_CLASSES.has(((midi % 12) + 12) % 12);
}

function formatBeats(beats: number): string {
  const rounded = Math.round(beats * 100) / 100;
  if (Number.isInteger(rounded)) return String(rounded);
  return rounded.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
}

let noteSequence = 0;

function makeNoteId(): string {
  noteSequence += 1;
  return `note-${Date.now().toString(36)}-${noteSequence.toString(36)}`;
}

/**
 * Compact DAW piano roll (C4–C6).
 *
 * Controlled: every edit is emitted through `onChange`. Notes can be added by
 * clicking the grid, moved/resized with the pointer, deleted with a
 * double-click (or Delete when focused), and nudged with the arrow keys.
 */
export function PianoRoll({
  notes,
  onChange,
  durationSec,
  bpm,
  pxPerSecond = DEFAULT_PX_PER_SECOND,
  playheadSec = 0,
  onSeek,
  className,
}: PianoRollProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const notesRef = useRef<SynthNote[]>(notes);
  const audioCtxRef = useRef<AudioContext | null>(null);

  useEffect(() => {
    notesRef.current = notes;
  }, [notes]);

  // Close the lazily-created preview context when the roll unmounts.
  useEffect(() => {
    return () => {
      const ctx = audioCtxRef.current;
      audioCtxRef.current = null;
      if (ctx) void ctx.close().catch(() => {});
    };
  }, []);

  // Safety net: if pointer capture is lost, never leave a drag stuck.
  useEffect(() => {
    const clear = (e: PointerEvent) => {
      const state = dragRef.current;
      if (!state || state.pointerId !== e.pointerId) return;
      dragRef.current = null;
      setDrag(null);
    };
    window.addEventListener("pointerup", clear);
    window.addEventListener("pointercancel", clear);
    return () => {
      window.removeEventListener("pointerup", clear);
      window.removeEventListener("pointercancel", clear);
    };
  }, []);

  const tempo = Math.max(1, bpm);
  const beatSec = 60 / tempo;
  const snapSec = beatSec * SNAP_BEATS;
  const minDurSec = beatSec * MIN_DURATION_BEATS;
  const pps = Math.max(4, pxPerSecond);
  const seconds = Math.max(1, durationSec);
  const gridW = seconds * pps;
  const gridH = ROWS * ROW_H;
  const beatPx = beatSec * pps;
  const barPx = beatPx * 4;
  const playheadX = clamp(playheadSec, 0, seconds) * pps;
  const barCount = Math.max(1, Math.ceil(seconds / (beatSec * 4)));
  const bars = Array.from({ length: barCount + 1 }, (_, index) => index);
  const snapTime = (sec: number) => round4(Math.round(sec / snapSec) * snapSec);

  const previewNote = (midi: number) => {
    try {
      let ctx = audioCtxRef.current;
      if (!ctx) {
        if (typeof window.AudioContext !== "function") return;
        ctx = new window.AudioContext();
        audioCtxRef.current = ctx;
      }
      if (ctx.state === "suspended") void ctx.resume().catch(() => {});
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const amp = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(midiToFrequency(midi), now);
      amp.gain.setValueAtTime(0.0001, now);
      amp.gain.exponentialRampToValueAtTime(0.2, now + 0.012);
      amp.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);
      osc.connect(amp);
      amp.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.18);
      osc.onended = () => {
        osc.disconnect();
        amp.disconnect();
      };
    } catch {
      // Autoplay policy or missing Web Audio: the blip is best-effort.
    }
  };

  const handleGridClick = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = clamp(e.clientX - rect.left, 0, Math.max(0, gridW - 1));
    const y = clamp(e.clientY - rect.top, 0, Math.max(0, gridH - 1));
    const midi = clamp(MAX_MIDI - Math.floor(y / ROW_H), MIN_MIDI, MAX_MIDI);
    const start = clamp(snapTime(x / pps), 0, Math.max(0, seconds - beatSec));
    const note: SynthNote = {
      id: makeNoteId(),
      midi,
      start,
      duration: beatSec,
      velocity: DEFAULT_VELOCITY,
    };
    onChange([...notes, note]);
    setSelectedId(note.id);
    previewNote(midi);
  };

  const deleteNote = (noteId: string) => {
    onChange(notesRef.current.filter((note) => note.id !== noteId));
    setSelectedId((current) => (current === noteId ? null : current));
  };

  const beginDrag = (
    e: ReactPointerEvent<HTMLElement>,
    note: SynthNote,
    mode: DragMode,
  ) => {
    if (e.button !== 0 || dragRef.current) return;
    e.stopPropagation();
    if (mode === "resize") e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Pointer capture unsupported: the window listener still clears the drag.
    }
    setSelectedId(note.id);
    const state: DragState = {
      mode,
      noteId: note.id,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origStart: note.start,
      origMidi: note.midi,
      origDuration: note.duration,
      previewStart: note.start,
      previewMidi: note.midi,
      previewDuration: note.duration,
      lastPreviewMidi: note.midi,
      moved: false,
    };
    dragRef.current = state;
    setDrag(state);
    previewNote(note.midi);
  };

  const handleDragMove = (e: ReactPointerEvent<HTMLElement>) => {
    const state = dragRef.current;
    if (!state || state.pointerId !== e.pointerId) return;
    const dx = e.clientX - state.startX;
    const dy = e.clientY - state.startY;
    if (Math.abs(dx) > 1 || Math.abs(dy) > 1) state.moved = true;

    if (state.mode === "move") {
      state.previewStart = clamp(
        snapTime(state.origStart + dx / pps),
        0,
        Math.max(0, seconds - state.origDuration),
      );
      state.previewMidi = clamp(state.origMidi - Math.round(dy / ROW_H), MIN_MIDI, MAX_MIDI);
      if (state.previewMidi !== state.lastPreviewMidi) {
        state.lastPreviewMidi = state.previewMidi;
        previewNote(state.previewMidi);
      }
    } else {
      state.previewDuration = clamp(
        snapTime(state.origDuration + dx / pps),
        minDurSec,
        Math.max(minDurSec, seconds - state.origStart),
      );
    }
    setDrag({ ...state });
  };

  const endDrag = (pointerId: number, commit: boolean) => {
    const state = dragRef.current;
    if (!state || state.pointerId !== pointerId) return;
    dragRef.current = null;
    setDrag(null);
    if (!commit || !state.moved) return;
    onChange(
      notesRef.current.map((note) => {
        if (note.id !== state.noteId) return note;
        return state.mode === "move"
          ? { ...note, start: state.previewStart, midi: state.previewMidi }
          : { ...note, duration: state.previewDuration };
      }),
    );
  };

  const handleNoteKeyDown = (
    e: ReactKeyboardEvent<HTMLButtonElement>,
    note: SynthNote,
  ) => {
    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      deleteNote(note.id);
      return;
    }
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setSelectedId(note.id);
      previewNote(note.midi);
      return;
    }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const delta = (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? snapSec * 4 : snapSec);
      onChange(
        notesRef.current.map((candidate) =>
          candidate.id === note.id
            ? { ...candidate, start: Math.max(0, round4(candidate.start + delta)) }
            : candidate,
        ),
      );
      return;
    }
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const midi = clamp(note.midi + (e.key === "ArrowUp" ? 1 : -1), MIN_MIDI, MAX_MIDI);
      onChange(
        notesRef.current.map((candidate) =>
          candidate.id === note.id ? { ...candidate, midi } : candidate,
        ),
      );
      previewNote(midi);
    }
  };

  const seekTo = (sec: number) => {
    onSeek?.(clamp(sec, 0, seconds));
  };

  const handleRulerClick = (e: ReactMouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    seekTo((e.clientX - rect.left) / pps);
  };

  const handleRulerKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekTo(playheadSec - beatSec);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seekTo(playheadSec + beatSec);
    } else if (e.key === "Home") {
      e.preventDefault();
      seekTo(0);
    } else if (e.key === "End") {
      e.preventDefault();
      seekTo(seconds);
    }
  };

  const renderNote = (note: SynthNote) => {
    const preview =
      drag && drag.noteId === note.id
        ? drag.mode === "move"
          ? { ...note, start: drag.previewStart, midi: drag.previewMidi }
          : { ...note, duration: drag.previewDuration }
        : note;
    if (preview.midi < MIN_MIDI || preview.midi > MAX_MIDI) return null;

    const selected = preview.id === selectedId;
    const isDragging = drag?.noteId === preview.id;
    const width = Math.max(6, preview.duration * pps);
    const top = (MAX_MIDI - preview.midi) * ROW_H;
    const durationBeats = formatBeats(preview.duration / beatSec);
    const beat = formatBeats(preview.start / beatSec + 1);
    const velocity = clamp(preview.velocity, 0.05, 1);

    return (
      <button
        key={preview.id}
        type="button"
        aria-label={`${noteName(preview.midi)} at beat ${beat}, ${durationBeats} ${
          durationBeats === "1" ? "beat" : "beats"
        }`}
        aria-pressed={selected}
        onClick={(e) => e.stopPropagation()}
        onDoubleClick={(e) => {
          e.stopPropagation();
          deleteNote(preview.id);
        }}
        onFocus={() => setSelectedId(preview.id)}
        onPointerDown={(e) => beginDrag(e, preview, "move")}
        onPointerMove={handleDragMove}
        onPointerUp={(e) => endDrag(e.pointerId, true)}
        onPointerCancel={(e) => endDrag(e.pointerId, false)}
        onKeyDown={(e) => handleNoteKeyDown(e, preview)}
        className="absolute rounded-[3px] overflow-hidden text-left select-none focus-visible:outline-2 focus-visible:outline-offset-1"
        style={{
          left: preview.start * pps,
          top: top + 1,
          width,
          height: ROW_H - 2,
          backgroundColor: selected
            ? "var(--color-accent)"
            : `color-mix(in oklab, var(--color-accent) ${Math.round(
                30 + velocity * 45,
              )}%, var(--color-paper-3))`,
          color: selected ? "var(--color-accent-ink)" : "var(--color-ink)",
          outlineColor: "var(--color-focus)",
          boxShadow: isDragging
            ? "0 4px 14px rgba(0,0,0,0.5)"
            : selected
              ? "0 0 0 1.5px var(--color-focus)"
              : "inset 0 0 0 1px rgba(255,255,255,0.14)",
          cursor: isDragging ? (drag?.mode === "resize" ? "ew-resize" : "grabbing") : "grab",
          opacity: isDragging ? 0.85 : 1,
          zIndex: isDragging ? 20 : selected ? 10 : 5,
          touchAction: "none",
        }}
      >
        {width > 26 && (
          <span
            className="pointer-events-none block px-1 text-[9px] kiln-figure truncate"
            style={{ lineHeight: `${ROW_H - 2}px` }}
          >
            {noteName(preview.midi)}
          </span>
        )}
        <span
          aria-hidden="true"
          onPointerDown={(e) => beginDrag(e, preview, "resize")}
          onPointerMove={handleDragMove}
          onPointerUp={(e) => endDrag(e.pointerId, true)}
          onPointerCancel={(e) => endDrag(e.pointerId, false)}
          className="absolute right-0 top-0 bottom-0"
          style={{
            width: 6,
            cursor: "ew-resize",
            backgroundColor: selected ? "rgba(0,0,0,0.25)" : "rgba(255,255,255,0.12)",
          }}
        />
      </button>
    );
  };

  return (
    <section
      aria-label="Piano roll"
      className={`kiln-well overflow-hidden min-w-0 ${className ?? ""}`}
      style={{ backgroundColor: "var(--color-paper-2)" }}
    >
      <div className="overflow-x-auto kiln-scroll">
        <div style={{ width: KEY_W + gridW }}>
          <div className="flex" style={{ height: RULER_H }}>
            <div
              className="sticky left-0 z-40 shrink-0 flex items-center justify-center border-r kiln-seam"
              style={{ width: KEY_W, backgroundColor: "var(--color-paper-2)" }}
            >
              <span className="kiln-figure text-[9px]" style={{ color: "var(--color-muted)" }}>
                C4–C6
              </span>
            </div>
            <div
              role="slider"
              tabIndex={0}
              aria-label="Playhead position"
              aria-valuemin={0}
              aria-valuemax={Math.round(seconds)}
              aria-valuenow={Math.round(clamp(playheadSec, 0, seconds))}
              aria-valuetext={`${clamp(playheadSec, 0, seconds).toFixed(1)} seconds`}
              className="relative shrink-0 cursor-pointer focus-visible:outline-2"
              style={{
                width: gridW,
                height: RULER_H,
                backgroundColor: "var(--color-paper-2)",
                outlineColor: "var(--color-focus)",
                backgroundImage:
                  "linear-gradient(to right, rgba(255,255,255,0.08) 1px, transparent 1px)",
                backgroundSize: `${barPx}px 100%`,
              }}
              onClick={handleRulerClick}
              onKeyDown={handleRulerKeyDown}
            >
              {barPx >= 28 &&
                bars.map((bar) => (
                  <span
                    key={bar}
                    className="absolute top-0 bottom-0"
                    style={{ left: bar * barPx }}
                  >
                    <span
                      className="absolute left-1 top-1/2 -translate-y-1/2 text-[9px] kiln-figure"
                      style={{ color: "var(--color-muted)" }}
                    >
                      {bar + 1}
                    </span>
                  </span>
                ))}
              <span
                aria-hidden="true"
                className="absolute top-0 bottom-0 pointer-events-none"
                style={{ left: playheadX, width: 1, backgroundColor: "var(--color-accent)" }}
              />
            </div>
          </div>

          <div className="flex">
            <div
              className="sticky left-0 z-30 shrink-0 border-r kiln-seam"
              style={{ width: KEY_W, backgroundColor: "var(--color-paper-2)" }}
            >
              {ROW_MIDIS.map((midi) => {
                const black = isBlackKey(midi);
                const showLabel = ((midi % 12) + 12) % 12 === 0;
                return (
                  <div
                    key={midi}
                    className="relative flex items-center justify-end pr-1 select-none"
                    style={{
                      height: ROW_H,
                      backgroundColor: black
                        ? "var(--color-paper-2)"
                        : "var(--color-paper-3)",
                      borderBottom: "1px solid var(--color-rule)",
                    }}
                  >
                    {black && (
                      <span
                        aria-hidden="true"
                        className="absolute inset-y-0 left-0 rounded-r-[2px]"
                        style={{
                          width: "60%",
                          backgroundColor: "oklch(10.5% 0.004 260)",
                          boxShadow: "inset -1px 0 0 rgba(255,255,255,0.05)",
                        }}
                      />
                    )}
                    {showLabel && (
                      <span
                        className="relative kiln-figure text-[8px]"
                        style={{ color: "var(--color-muted)" }}
                      >
                        {noteName(midi)}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>

            <div
              className="relative shrink-0 cursor-crosshair"
              onClick={handleGridClick}
              style={{
                width: gridW,
                height: gridH,
                backgroundColor: "var(--color-paper)",
                backgroundImage: [
                  "linear-gradient(to right, rgba(255,255,255,0.1) 1px, transparent 1px)",
                  "linear-gradient(to right, rgba(255,255,255,0.045) 1px, transparent 1px)",
                ].join(", "),
                backgroundSize: `${barPx}px 100%, ${beatPx}px 100%`,
                touchAction: "manipulation",
              }}
            >
              {ROW_MIDIS.map((midi, index) => (
                <div
                  key={midi}
                  aria-hidden="true"
                  className="absolute left-0 right-0 pointer-events-none"
                  style={{
                    top: index * ROW_H,
                    height: ROW_H,
                    backgroundColor: isBlackKey(midi) ? "rgba(0,0,0,0.2)" : "transparent",
                    borderBottom: "1px solid rgba(255,255,255,0.025)",
                  }}
                />
              ))}
              <div
                aria-hidden="true"
                className="absolute top-0 bottom-0 pointer-events-none z-10"
                style={{
                  left: playheadX,
                  width: 1,
                  backgroundColor: "var(--color-accent)",
                  opacity: 0.8,
                }}
              />
              {notes.map(renderNote)}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
