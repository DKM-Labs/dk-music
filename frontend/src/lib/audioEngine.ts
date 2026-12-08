import { createEffectChain, type EffectConfig } from "./effects";
import {
  DEFAULT_SYNTH_SETTINGS,
  renderNotesToBuffer,
  type SynthNote,
  type SynthSettings,
} from "./synth";
import {
  clipSourceUrl,
  projectEnd,
  type Project,
  type ProjectClip,
  type ProjectTrack,
} from "../types/project";

/** Lightweight mix snapshot so live mixer changes can reach sounding voices. */
export interface MixSnapshot {
  masterGain: number;
  tracks: Array<{
    id: string;
    volume: number;
    pan: number;
    muted: boolean;
    soloed: boolean;
    effects?: EffectConfig[];
  }>;
}

export interface PlayOptions {
  masterGain?: number;
  onEnded?: () => void;
  onError?: (message: string) => void;
}

interface Voice {
  trackId: string;
  source: AudioBufferSourceNode;
  clipGain: GainNode;
  trackGain: GainNode;
  panner: StereoPannerNode;
}

interface ChainEntry {
  key: string;
  chain: ReturnType<typeof createEffectChain>;
}

const MAX_MIDI_CACHE = 24;
const WAVEFORMS: OscillatorType[] = ["sine", "square", "sawtooth", "triangle"];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

function effectsKey(effects: EffectConfig[] | undefined): string {
  return JSON.stringify(effects ?? []);
}

/** Coerce the backend's loose synth record into typed synth settings. */
function synthSettingsFrom(raw: Record<string, number | string> | undefined): SynthSettings {
  const source = raw ?? {};
  const waveformRaw = source.waveform;
  const waveform =
    typeof waveformRaw === "string" && WAVEFORMS.includes(waveformRaw as OscillatorType)
      ? (waveformRaw as OscillatorType)
      : DEFAULT_SYNTH_SETTINGS.waveform;
  const numeric = (key: "attack" | "decay" | "sustain" | "release" | "gain", fallback: number) => {
    const value = source[key];
    const parsed = typeof value === "number" ? value : Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  };
  return {
    waveform,
    attack: numeric("attack", DEFAULT_SYNTH_SETTINGS.attack),
    decay: numeric("decay", DEFAULT_SYNTH_SETTINGS.decay),
    sustain: numeric("sustain", DEFAULT_SYNTH_SETTINGS.sustain),
    release: numeric("release", DEFAULT_SYNTH_SETTINGS.release),
    gain: numeric("gain", DEFAULT_SYNTH_SETTINGS.gain),
  };
}

/** Stable cache key: note ids are ignored so only audible changes re-render. */
function midiRenderKey(notes: SynthNote[], settings: SynthSettings): string {
  const noteKey = notes
    .map(
      (note) =>
        `${Math.round(note.midi)}:${round4(note.start)}:${round4(note.duration)}:${round4(note.velocity)}`,
    )
    .join("|");
  return [
    settings.waveform,
    round4(settings.attack),
    round4(settings.decay),
    round4(settings.sustain),
    round4(settings.release),
    round4(settings.gain),
    noteKey,
  ].join(":");
}

/** Envelope value (0..gain) at `t` seconds into a segment of `duration`. */
function envelopeAt(
  t: number,
  duration: number,
  gain: number,
  fadeIn: number,
  fadeOut: number,
): number {
  let value = Math.max(0, gain);
  if (fadeIn > 0 && t < fadeIn) {
    value *= clamp(t / fadeIn, 0, 1);
  }
  const fadeOutStart = duration - fadeOut;
  if (fadeOut > 0 && t > fadeOutStart) {
    value *= clamp((duration - t) / fadeOut, 0, 1);
  }
  return Math.max(0, value);
}

/**
 * Framework-free WebAudio multitrack player.
 *
 * Fetches + decodes clip sources (cached by source), renders MIDI tracks to
 * buffers (cached by notes + synth hash), schedules every audible track from a
 * playhead position, and applies track volume/pan/mute/solo, effect chains and
 * clip gain/fade envelopes through gain node automation.
 */
export class AudioEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private voices: Voice[] = [];
  private chains = new Map<string, ChainEntry>();
  private bufferCache = new Map<string, Promise<AudioBuffer>>();
  private midiCache = new Map<string, Promise<AudioBuffer>>();
  private endTimer: number | null = null;
  private onEnded: (() => void) | null = null;
  private playing = false;
  private startPosition = 0;
  private startCtxTime = 0;
  private generation = 0;

  get isPlaying(): boolean {
    return this.playing;
  }

  /** Current playhead in seconds (project timeline). */
  get currentTime(): number {
    if (!this.playing || !this.ctx) return this.startPosition;
    return this.startPosition + Math.max(0, this.ctx.currentTime - this.startCtxTime);
  }

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const Ctor =
        window.AudioContext ??
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!Ctor) throw new Error("Web Audio is not supported in this browser");
      this.ctx = new Ctor();
      this.master = this.ctx.createGain();
      this.master.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  /** Fetch + decode a clip source, cached by source path. */
  decode(source: string): Promise<AudioBuffer> {
    const cached = this.bufferCache.get(source);
    if (cached) return cached;

    const ctx = this.ensureContext();
    const pending = (async () => {
      const res = await fetch(clipSourceUrl(source));
      if (!res.ok) throw new Error(`Could not load audio (${res.status})`);
      const data = await res.arrayBuffer();
      return ctx.decodeAudioData(data);
    })();

    pending.catch(() => {
      this.bufferCache.delete(source);
    });
    this.bufferCache.set(source, pending);
    return pending;
  }

  /** Render a MIDI track's notes, cached by a hash of notes + synth settings. */
  private renderMidi(track: ProjectTrack, sampleRate: number): Promise<AudioBuffer> {
    const notes = track.notes ?? [];
    const settings = synthSettingsFrom(track.synth);
    const key = midiRenderKey(notes, settings);
    const cached = this.midiCache.get(key);
    if (cached) return cached;

    const noteEnd = notes.reduce(
      (end, note) => Math.max(end, note.start + note.duration),
      0,
    );
    const duration = Math.max(1, noteEnd);
    const pending = renderNotesToBuffer(notes, settings, duration, sampleRate);
    pending.catch(() => {
      this.midiCache.delete(key);
    });
    this.midiCache.set(key, pending);
    if (this.midiCache.size > MAX_MIDI_CACHE) {
      const oldest = this.midiCache.keys().next().value;
      if (oldest !== undefined) this.midiCache.delete(oldest);
    }
    return pending;
  }

  /** Get (or rebuild) the effect chain feeding `master` for one track. */
  private getChain(
    trackId: string,
    effects: EffectConfig[] | undefined,
    ctx: AudioContext,
    master: AudioNode,
  ): AudioNode {
    const key = effectsKey(effects);
    const existing = this.chains.get(trackId);
    if (existing && existing.key === key) return existing.chain.input;

    const next = createEffectChain(ctx, effects ?? []);
    next.output.connect(master);
    for (const voice of this.voices) {
      if (voice.trackId !== trackId) continue;
      try {
        voice.panner.disconnect();
      } catch {
        // Already disconnected.
      }
      voice.panner.connect(next.input);
    }
    if (existing) existing.chain.dispose();
    this.chains.set(trackId, { key, chain: next });
    return next.input;
  }

  private disposeChains(): void {
    for (const entry of this.chains.values()) {
      entry.chain.dispose();
    }
    this.chains.clear();
  }

  private scheduleSegment(params: {
    buffer: AudioBuffer;
    timelineStart: number;
    timelineDuration: number;
    sourceOffset: number;
    fromSec: number;
    startAt: number;
    destination: AudioNode;
    trackId: string;
    gain: number;
    fadeIn: number;
    fadeOut: number;
    trackGain: number;
    pan: number;
  }): void {
    const ctx = this.ctx;
    if (!ctx) return;
    const {
      buffer,
      timelineStart,
      timelineDuration,
      sourceOffset,
      fromSec,
      startAt,
      destination,
      trackId,
      gain,
      fadeIn,
      fadeOut,
      trackGain,
      pan,
    } = params;

    const segmentEnd = timelineStart + timelineDuration;
    if (segmentEnd <= fromSec) return;
    const effectiveStart = Math.max(timelineStart, fromSec);
    const when = startAt + (effectiveStart - fromSec);
    const offset = Math.max(0, sourceOffset + (effectiveStart - timelineStart));
    const available = Math.max(0, buffer.duration - offset);
    const playDur = Math.min(segmentEnd - effectiveStart, available);
    if (playDur <= 0) return;

    const source = ctx.createBufferSource();
    source.buffer = buffer;

    const clipGain = ctx.createGain();
    const gainParam = clipGain.gain;
    const rel = effectiveStart - timelineStart;
    gainParam.setValueAtTime(envelopeAt(rel, timelineDuration, gain, fadeIn, fadeOut), when);
    if (fadeIn > 0 && rel < fadeIn) {
      gainParam.linearRampToValueAtTime(Math.max(0, gain), when + (fadeIn - rel));
    }
    if (fadeOut > 0) {
      const fadeOutStartRel = timelineDuration - fadeOut;
      if (fadeOutStartRel > rel) {
        gainParam.setValueAtTime(Math.max(0, gain), when + (fadeOutStartRel - rel));
      }
      gainParam.linearRampToValueAtTime(0, when + playDur);
    }

    const perTrackGain = ctx.createGain();
    perTrackGain.gain.value = trackGain;
    const panner = ctx.createStereoPanner();
    panner.pan.value = pan;

    source.connect(clipGain);
    clipGain.connect(perTrackGain);
    perTrackGain.connect(panner);
    panner.connect(destination);
    source.start(when, offset, playDur);

    const voice: Voice = { trackId, source, clipGain, trackGain: perTrackGain, panner };
    source.onended = () => {
      source.disconnect();
      clipGain.disconnect();
      perTrackGain.disconnect();
      panner.disconnect();
      this.voices = this.voices.filter((v) => v !== voice);
    };
    this.voices.push(voice);
  }

  /**
   * Start playback at `fromSec`. Returns false when playback was superseded
   * (stop/seek) while buffers were still decoding, or when there is nothing to
   * play past `fromSec`.
   */
  async play(project: Project, fromSec: number, options: PlayOptions = {}): Promise<boolean> {
    this.stop();
    const generation = this.generation;
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") {
      try {
        await ctx.resume();
      } catch {
        // Autoplay policy: playback will simply stay silent until a gesture.
      }
    }

    const anySolo = project.tracks.some((track) => track.soloed && !track.muted);
    const audioPending: Array<{
      trackId: string;
      trackGain: number;
      pan: number;
      effects: EffectConfig[];
      clip: ProjectClip;
    }> = [];
    const midiPending: Array<{
      trackId: string;
      trackGain: number;
      pan: number;
      effects: EffectConfig[];
      track: ProjectTrack;
    }> = [];

    for (const track of project.tracks) {
      if (track.muted || (anySolo && !track.soloed)) continue;
      const trackGain = clamp(track.volume, 0, 2);
      const pan = clamp(track.pan, -1, 1);
      const effects = track.effects ?? [];
      if (track.kind === "midi") {
        if ((track.notes ?? []).length > 0) {
          midiPending.push({ trackId: track.id, trackGain, pan, effects, track });
        }
        continue;
      }
      for (const clip of track.clips) {
        if (clip.duration_sec <= 0) continue;
        if (clip.start_sec + clip.duration_sec <= fromSec) continue;
        audioPending.push({ trackId: track.id, trackGain, pan, effects, clip });
      }
    }

    const errors: string[] = [];
    const audioBuffers = await Promise.all(
      audioPending.map(async ({ clip }) => {
        try {
          return await this.decode(clip.source);
        } catch (e) {
          errors.push(e instanceof Error ? e.message : String(e));
          return null;
        }
      }),
    );
    const midiBuffers = await Promise.all(
      midiPending.map(async ({ track }) => {
        try {
          return await this.renderMidi(track, ctx.sampleRate);
        } catch (e) {
          errors.push(e instanceof Error ? e.message : String(e));
          return null;
        }
      }),
    );
    if (generation !== this.generation) return false;
    if (errors.length > 0) {
      options.onError?.(
        `${errors.length} track${errors.length === 1 ? "" : "s"} could not be loaded for playback: ${errors[0]}`,
      );
    }

    const master = this.master;
    if (!master) return false;

    const startAt = ctx.currentTime + 0.08;
    this.startCtxTime = startAt;
    this.startPosition = Math.max(0, fromSec);
    this.playing = true;
    this.onEnded = options.onEnded ?? null;
    master.gain.setValueAtTime(
      clamp(options.masterGain ?? project.master_gain, 0, 4),
      ctx.currentTime,
    );

    audioPending.forEach(({ trackId, trackGain, pan, effects, clip }, index) => {
      const buffer = audioBuffers[index];
      if (!buffer) return;
      const destination = this.getChain(trackId, effects, ctx, master);
      this.scheduleSegment({
        buffer,
        timelineStart: clip.start_sec,
        timelineDuration: clip.duration_sec,
        sourceOffset: clip.offset_sec,
        fromSec,
        startAt,
        destination,
        trackId,
        gain: clip.gain,
        fadeIn: clip.fade_in,
        fadeOut: clip.fade_out,
        trackGain,
        pan,
      });
    });

    const endSec = projectEnd(project);
    midiPending.forEach(({ trackId, trackGain, pan, effects }, index) => {
      const buffer = midiBuffers[index];
      if (!buffer) return;
      const destination = this.getChain(trackId, effects, ctx, master);
      this.scheduleSegment({
        buffer,
        timelineStart: 0,
        timelineDuration: buffer.duration,
        sourceOffset: 0,
        fromSec,
        startAt,
        destination,
        trackId,
        gain: 1,
        fadeIn: 0,
        fadeOut: 0,
        trackGain,
        pan,
      });
    });

    if (endSec <= this.startPosition) {
      this.playing = false;
      return false;
    }
    const delayMs = Math.max(0, (startAt + (endSec - this.startPosition) - ctx.currentTime) * 1000);
    this.endTimer = window.setTimeout(() => {
      if (generation !== this.generation) return;
      this.endTimer = null;
      this.playing = false;
      this.startPosition = endSec;
      const ended = this.onEnded;
      this.onEnded = null;
      this.disconnectVoices();
      this.disposeChains();
      ended?.();
    }, delayMs);

    return true;
  }

  /** Stop playback and return the position where it stopped. */
  stop(): number {
    const position = this.currentTime;
    this.generation++;
    if (this.endTimer !== null) {
      window.clearTimeout(this.endTimer);
      this.endTimer = null;
    }
    this.playing = false;
    this.startPosition = Math.max(0, position);
    this.onEnded = null;
    for (const voice of this.voices) {
      try {
        voice.source.onended = null;
        voice.source.stop();
      } catch {
        // Source already ended.
      }
      try {
        voice.source.disconnect();
        voice.clipGain.disconnect();
        voice.trackGain.disconnect();
        voice.panner.disconnect();
      } catch {
        // Already disconnected.
      }
    }
    this.voices = [];
    this.disposeChains();
    return this.startPosition;
  }

  /** Apply live mixer changes (levels, pan, effects) to sounding voices. */
  applyMix(mix: MixSnapshot): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const master = this.master;
    if (master) {
      master.gain.setTargetAtTime(clamp(mix.masterGain, 0, 4), now, 0.02);
    }
    const anySolo = mix.tracks.some((track) => track.soloed && !track.muted);
    const byId = new Map(mix.tracks.map((track) => [track.id, track]));
    for (const voice of this.voices) {
      const track = byId.get(voice.trackId);
      if (!track) continue;
      const gain = track.muted || (anySolo && !track.soloed) ? 0 : clamp(track.volume, 0, 2);
      voice.trackGain.gain.setTargetAtTime(gain, now, 0.02);
      voice.panner.pan.setTargetAtTime(clamp(track.pan, -1, 1), now, 0.02);
    }
    if (master) {
      for (const track of mix.tracks) {
        if (track.effects && this.chains.has(track.id)) {
          this.getChain(track.id, track.effects, this.ctx, master);
        }
      }
    }
  }

  private disconnectVoices(): void {
    for (const voice of this.voices) {
      voice.source.disconnect();
      voice.clipGain.disconnect();
      voice.trackGain.disconnect();
      voice.panner.disconnect();
    }
    this.voices = [];
  }

  destroy(): void {
    this.stop();
    if (this.ctx) {
      const ctx = this.ctx;
      this.ctx = null;
      this.master = null;
      void ctx.close().catch(() => {});
    }
    this.bufferCache.clear();
    this.midiCache.clear();
  }
}
