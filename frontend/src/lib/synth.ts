/**
 * Framework-free Web Audio synth helpers shared by the studio piano roll.
 *
 * Everything here works on plain data (`SynthNote` / `SynthSettings`) so it can
 * be used from React components, offline rendering, or tests without a DOM
 * framework. Note times are in seconds relative to the timeline start.
 */

export interface SynthNote {
  id: string;
  midi: number;
  start: number;
  duration: number;
  velocity: number;
}

export interface SynthSettings {
  waveform: OscillatorType;
  attack: number;
  decay: number;
  sustain: number;
  release: number;
  gain: number;
}

export const DEFAULT_SYNTH_SETTINGS: SynthSettings = {
  // Must mirror backend/studio_service.py DEFAULT_SYNTH (authoritative).
  waveform: "sine",
  attack: 0.01,
  decay: 0.1,
  sustain: 0.7,
  release: 0.2,
  gain: 0.25,
};

const A4_MIDI = 69;
const A4_HZ = 440;
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"] as const;

/** Equal-temperament frequency for a MIDI pitch (69 → 440 Hz). */
export function midiToFrequency(midi: number): number {
  return A4_HZ * 2 ** ((midi - A4_MIDI) / 12);
}

/** Scientific pitch name for a MIDI pitch (60 → "C4"). */
export function noteName(midi: number): string {
  const rounded = Math.round(midi);
  const pitchClass = ((rounded % 12) + 12) % 12;
  const octave = Math.floor(rounded / 12) - 1;
  return `${NOTE_NAMES[pitchClass]}${octave}`;
}

/** Chord intervals in semitones from the root. */
export const CHORDS: Record<string, number[]> = {
  major: [0, 4, 7],
  minor: [0, 3, 7],
  dom7: [0, 4, 7, 10],
  maj7: [0, 4, 7, 11],
  min7: [0, 3, 7, 10],
  sus2: [0, 2, 7],
  sus4: [0, 5, 7],
  dim: [0, 3, 6],
};

/** Scale intervals in semitones from the root. */
export const SCALES: Record<string, number[]> = {
  major: [0, 2, 4, 5, 7, 9, 11],
  minor: [0, 2, 3, 5, 7, 8, 10],
  dorian: [0, 2, 3, 5, 7, 9, 10],
  mixolydian: [0, 2, 4, 5, 7, 9, 10],
  pentatonic: [0, 2, 4, 7, 9],
};

/** Absolute MIDI pitches of a chord built on `rootMidi`. Unknown names fall back to major. */
export function chordNotes(rootMidi: number, chord: string): number[] {
  const intervals = CHORDS[chord] ?? CHORDS.major;
  return intervals.map((interval) => rootMidi + interval);
}

/** Absolute MIDI pitches of a scale built on `rootMidi`. Unknown names fall back to major. */
export function scaleNotes(rootMidi: number, scale: string): number[] {
  const intervals = SCALES[scale] ?? SCALES.major;
  return intervals.map((interval) => rootMidi + interval);
}

/**
 * Lay a chord/set of notes out sequentially as an arpeggio.
 *
 * Pitches are ordered by the pattern, the first note keeps the earliest start
 * of the input, and each following note is `stepSec` later. Durations are
 * gated to the step so the run stays clean.
 */
export function arpeggiate(
  notes: SynthNote[],
  pattern: "up" | "down" | "updown",
  stepSec: number,
): SynthNote[] {
  if (notes.length === 0) return [];
  const step = Math.max(0.001, stepSec);
  const baseStart = Math.min(...notes.map((note) => note.start));
  const ascending = [...notes].sort((a, b) => a.midi - b.midi);

  let ordered: SynthNote[];
  if (pattern === "down") {
    ordered = [...ascending].reverse();
  } else if (pattern === "updown") {
    const descending = [...ascending].reverse().slice(1, -1);
    ordered = [...ascending, ...descending];
  } else {
    ordered = ascending;
  }

  return ordered.map((note, index) => ({
    ...note,
    id: `${note.id}-arp-${index}`,
    start: baseStart + index * step,
    duration: Math.min(note.duration, step),
  }));
}

/**
 * Standard DAW "musical typing" layout: the home row plays the white keys and
 * the row above it plays the black keys ("a" = C, "w" = C#, "s" = D, …).
 */
export const MUSICAL_TYPING: Record<string, number> = {
  a: 0,
  w: 1,
  s: 2,
  e: 3,
  d: 4,
  f: 5,
  t: 6,
  g: 7,
  y: 8,
  h: 9,
  u: 10,
  j: 11,
  k: 12,
  o: 13,
  l: 14,
  p: 15,
  ";": 16,
};

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

/**
 * Schedule `notes` on a Web Audio context with the same ADSR envelope math as
 * the backend exporter (backend/studio_service.py `_adsr_at`): the release is
 * clamped into the note so it always ends at the note end, and attack/decay/
 * release lengths are rounded to whole samples.
 *
 * Returns the oscillator sources so callers can stop them early (e.g. when the
 * transport stops). Sources disconnect themselves when they end.
 */
export function scheduleNotes(
  ctx: BaseAudioContext,
  destination: AudioNode,
  notes: SynthNote[],
  settings: SynthSettings,
  when: number,
): AudioScheduledSourceNode[] {
  const sampleRate = ctx.sampleRate;
  const attack = Math.max(0, settings.attack);
  const decay = Math.max(0, settings.decay);
  const sustain = clamp01(settings.sustain);
  const release = Math.max(0, settings.release);
  const masterGain = Math.max(0, settings.gain);
  const startAt = Math.max(0, when);
  const sources: AudioScheduledSourceNode[] = [];

  for (const note of notes) {
    const peak = masterGain * clamp01(note.velocity);
    if (peak <= 0 || !(note.duration > 0)) continue;

    const noteStart = startAt + Math.max(0, note.start);
    const noteLen = Math.max(1, Math.round(note.duration * sampleRate));
    const noteEnd = noteStart + noteLen / sampleRate;
    const a = Math.min(noteLen, Math.max(0, Math.round(attack * sampleRate)));
    const d = Math.min(noteLen - a, Math.max(0, Math.round(decay * sampleRate)));
    const r = Math.min(noteLen - a - d, Math.max(0, Math.round(release * sampleRate)));

    const osc = ctx.createOscillator();
    osc.type = settings.waveform;
    osc.frequency.setValueAtTime(midiToFrequency(note.midi), noteStart);

    const amp = ctx.createGain();
    const env = amp.gain;
    // Value at the note start follows _adsr_at's piecewise definition.
    const startValue = a > 0 ? 0 : d > 0 ? 1 : sustain;
    env.setValueAtTime(peak * startValue, noteStart);
    if (a > 0) {
      env.linearRampToValueAtTime(peak, noteStart + a / sampleRate);
    }
    if (d > 0) {
      env.linearRampToValueAtTime(peak * sustain, noteStart + (a + d) / sampleRate);
    } else if (a > 0) {
      // After the attack the envelope falls back to the sustain baseline.
      env.setValueAtTime(peak * sustain, noteStart + a / sampleRate);
    }
    if (r > 0) {
      env.setValueAtTime(peak * sustain, noteStart + (noteLen - r) / sampleRate);
      env.linearRampToValueAtTime(0, noteEnd);
    }

    osc.connect(amp);
    amp.connect(destination);
    osc.start(noteStart);
    osc.stop(noteEnd);
    osc.onended = () => {
      osc.disconnect();
      amp.disconnect();
    };
    sources.push(osc);
  }

  return sources;
}

/**
 * Render notes to an AudioBuffer with an OfflineAudioContext, reusing the same
 * scheduling path as live playback.
 */
export async function renderNotesToBuffer(
  notes: SynthNote[],
  settings: SynthSettings,
  durationSec: number,
  sampleRate = 44100,
): Promise<AudioBuffer> {
  const seconds = Math.max(0.05, durationSec);
  const rate = Math.max(8000, Math.round(sampleRate));
  const frames = Math.max(1, Math.ceil(seconds * rate));
  const ctx = new OfflineAudioContext(2, frames, rate);
  scheduleNotes(ctx, ctx.destination, notes, settings, 0);
  return ctx.startRendering();
}
