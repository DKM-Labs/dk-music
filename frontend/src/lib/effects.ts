/**
 * Framework-free WebAudio effect definitions and chain builder.
 *
 * Every effect is rendered with native WebAudio nodes, so the same chain can
 * run in the studio player, an offline render or a test harness. Disabled
 * effects are bypassed and an empty chain is a single pass-through GainNode.
 */

export type EffectType = "reverb" | "delay" | "compressor" | "eq3" | "distortion" | "chorus";

export interface EffectParamDef {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
  unit?: string;
}

export interface EffectDefinition {
  label: string;
  description: string;
  params: EffectParamDef[];
}

export interface EffectConfig {
  id: string;
  type: EffectType;
  enabled: boolean;
  params: Record<string, number>;
}

export const EFFECT_DEFINITIONS: Record<EffectType, EffectDefinition> = {
  reverb: {
    label: "Reverb",
    description: "Convolution room tail from a generated stereo impulse response.",
    params: [
      { key: "mix", label: "Mix", min: 0, max: 1, step: 0.01, default: 0.35 },
      { key: "decay", label: "Decay", min: 0.2, max: 8, step: 0.1, default: 2.4, unit: "s" },
      { key: "preDelay", label: "Pre-delay", min: 0, max: 0.2, step: 0.005, default: 0.02, unit: "s" },
    ],
  },
  delay: {
    label: "Delay",
    description: "Feedback echo with a wet/dry blend.",
    params: [
      { key: "time", label: "Time", min: 0.02, max: 1.5, step: 0.01, default: 0.3, unit: "s" },
      { key: "feedback", label: "Feedback", min: 0, max: 0.9, step: 0.01, default: 0.35 },
      { key: "mix", label: "Mix", min: 0, max: 1, step: 0.01, default: 0.3 },
    ],
  },
  compressor: {
    label: "Compressor",
    description: "Dynamic range control to glue levels and tame peaks.",
    params: [
      { key: "threshold", label: "Threshold", min: -100, max: 0, step: 1, default: -24, unit: "dB" },
      { key: "knee", label: "Knee", min: 0, max: 40, step: 1, default: 30, unit: "dB" },
      { key: "ratio", label: "Ratio", min: 1, max: 20, step: 1, default: 4, unit: ":1" },
      { key: "attack", label: "Attack", min: 0, max: 1, step: 0.001, default: 0.003, unit: "s" },
      { key: "release", label: "Release", min: 0, max: 1, step: 0.01, default: 0.25, unit: "s" },
    ],
  },
  eq3: {
    label: "3-band EQ",
    description: "Low shelf, mid bell and high shelf tone shaping.",
    params: [
      { key: "low", label: "Low", min: -24, max: 24, step: 0.5, default: 0, unit: "dB" },
      { key: "mid", label: "Mid", min: -24, max: 24, step: 0.5, default: 0, unit: "dB" },
      { key: "high", label: "High", min: -24, max: 24, step: 0.5, default: 0, unit: "dB" },
    ],
  },
  distortion: {
    label: "Distortion",
    description: "Waveshaping drive with a tone filter and wet/dry blend.",
    params: [
      { key: "drive", label: "Drive", min: 1, max: 100, step: 1, default: 20 },
      { key: "tone", label: "Tone", min: 400, max: 12000, step: 100, default: 4000, unit: "Hz" },
      { key: "mix", label: "Mix", min: 0, max: 1, step: 0.01, default: 0.6 },
    ],
  },
  chorus: {
    label: "Chorus",
    description: "LFO-modulated delay for width and shimmer.",
    params: [
      { key: "rate", label: "Rate", min: 0.05, max: 8, step: 0.05, default: 1.5, unit: "Hz" },
      { key: "depth", label: "Depth", min: 0, max: 1, step: 0.01, default: 0.4 },
      { key: "mix", label: "Mix", min: 0, max: 1, step: 0.01, default: 0.4 },
    ],
  },
};

let effectCounter = 0;

export function createDefaultEffect(type: EffectType): EffectConfig {
  const params: Record<string, number> = {};
  for (const def of EFFECT_DEFINITIONS[type].params) {
    params[def.key] = def.default;
  }
  effectCounter += 1;
  return {
    id: `${type}-${Date.now().toString(36)}-${effectCounter.toString(36)}`,
    type,
    enabled: true,
    params,
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Read a parameter clamped to its definition, falling back to the default. */
function readParam(type: EffectType, params: Record<string, number>, key: string): number {
  const def = EFFECT_DEFINITIONS[type].params.find((param) => param.key === key);
  if (!def) return 0;
  const raw = params[key];
  const value = Number.isFinite(raw) ? raw : def.default;
  return clamp(value, def.min, def.max);
}

interface Stage {
  input: AudioNode;
  output: AudioNode;
}

interface WetDry {
  input: GainNode;
  output: GainNode;
  wet: GainNode;
  dry: GainNode;
}

/**
 * Shared wet/dry split. Callers feed `input` into their effect and connect the
 * effect output to `wet`; `output` carries the blended result.
 */
function createWetDry(ctx: BaseAudioContext, mix: number, nodes: AudioNode[]): WetDry {
  const input = ctx.createGain();
  const output = ctx.createGain();
  const wet = ctx.createGain();
  const dry = ctx.createGain();
  const clamped = clamp(mix, 0, 1);
  wet.gain.value = clamped;
  dry.gain.value = 1 - clamped;
  input.connect(dry);
  dry.connect(output);
  wet.connect(output);
  nodes.push(input, output, wet, dry);
  return { input, output, wet, dry };
}

/** Stereo noise impulse with an exponential decay reaching -60 dB at `decay`. */
function createImpulseResponse(ctx: BaseAudioContext, decay: number): AudioBuffer {
  const duration = clamp(decay, 0.2, 8);
  const length = Math.max(1, Math.round(ctx.sampleRate * duration));
  const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
  const decayRate = 6.907_755 / duration;
  for (let channel = 0; channel < buffer.numberOfChannels; channel += 1) {
    const data = buffer.getChannelData(channel);
    for (let index = 0; index < length; index += 1) {
      const time = index / ctx.sampleRate;
      const envelope = Math.exp(-time * decayRate);
      data[index] = (Math.random() * 2 - 1) * envelope;
    }
  }
  return buffer;
}

function createDistortionCurve(drive: number): Float32Array<ArrayBuffer> {
  const samples = 2048;
  const curve = new Float32Array(samples);
  const amount = Math.max(1, drive);
  const normalizer = Math.tanh(amount);
  for (let index = 0; index < samples; index += 1) {
    const x = (index / (samples - 1)) * 2 - 1;
    curve[index] = Math.tanh(amount * x) / normalizer;
  }
  return curve;
}

function buildReverb(ctx: BaseAudioContext, params: Record<string, number>, nodes: AudioNode[]): Stage {
  const split = createWetDry(ctx, readParam("reverb", params, "mix"), nodes);
  const preDelay = ctx.createDelay(0.5);
  preDelay.delayTime.value = readParam("reverb", params, "preDelay");
  const convolver = ctx.createConvolver();
  convolver.buffer = createImpulseResponse(ctx, readParam("reverb", params, "decay"));
  split.input.connect(preDelay);
  preDelay.connect(convolver);
  convolver.connect(split.wet);
  nodes.push(preDelay, convolver);
  return { input: split.input, output: split.output };
}

function buildDelay(ctx: BaseAudioContext, params: Record<string, number>, nodes: AudioNode[]): Stage {
  const split = createWetDry(ctx, readParam("delay", params, "mix"), nodes);
  const delay = ctx.createDelay(2);
  delay.delayTime.value = readParam("delay", params, "time");
  const feedback = ctx.createGain();
  feedback.gain.value = readParam("delay", params, "feedback");
  split.input.connect(delay);
  delay.connect(feedback);
  feedback.connect(delay);
  delay.connect(split.wet);
  nodes.push(delay, feedback);
  return { input: split.input, output: split.output };
}

function buildCompressor(
  ctx: BaseAudioContext,
  params: Record<string, number>,
  nodes: AudioNode[],
): Stage {
  const compressor = ctx.createDynamicsCompressor();
  compressor.threshold.value = readParam("compressor", params, "threshold");
  compressor.knee.value = readParam("compressor", params, "knee");
  compressor.ratio.value = readParam("compressor", params, "ratio");
  compressor.attack.value = readParam("compressor", params, "attack");
  compressor.release.value = readParam("compressor", params, "release");
  nodes.push(compressor);
  return { input: compressor, output: compressor };
}

function buildEq3(ctx: BaseAudioContext, params: Record<string, number>, nodes: AudioNode[]): Stage {
  const low = ctx.createBiquadFilter();
  low.type = "lowshelf";
  low.frequency.value = 320;
  low.gain.value = readParam("eq3", params, "low");

  const mid = ctx.createBiquadFilter();
  mid.type = "peaking";
  mid.frequency.value = 1000;
  mid.Q.value = 1;
  mid.gain.value = readParam("eq3", params, "mid");

  const high = ctx.createBiquadFilter();
  high.type = "highshelf";
  high.frequency.value = 3200;
  high.gain.value = readParam("eq3", params, "high");

  low.connect(mid);
  mid.connect(high);
  nodes.push(low, mid, high);
  return { input: low, output: high };
}

function buildDistortion(
  ctx: BaseAudioContext,
  params: Record<string, number>,
  nodes: AudioNode[],
): Stage {
  const split = createWetDry(ctx, readParam("distortion", params, "mix"), nodes);
  const shaper = ctx.createWaveShaper();
  shaper.curve = createDistortionCurve(readParam("distortion", params, "drive"));
  shaper.oversample = "4x";
  const tone = ctx.createBiquadFilter();
  tone.type = "lowpass";
  tone.frequency.value = readParam("distortion", params, "tone");
  split.input.connect(shaper);
  shaper.connect(tone);
  tone.connect(split.wet);
  nodes.push(shaper, tone);
  return { input: split.input, output: split.output };
}

function buildChorus(
  ctx: BaseAudioContext,
  params: Record<string, number>,
  nodes: AudioNode[],
  oscillators: OscillatorNode[],
): Stage {
  const split = createWetDry(ctx, readParam("chorus", params, "mix"), nodes);
  const delay = ctx.createDelay(0.1);
  delay.delayTime.value = 0.03;
  const lfo = ctx.createOscillator();
  lfo.type = "sine";
  lfo.frequency.value = readParam("chorus", params, "rate");
  const depth = ctx.createGain();
  depth.gain.value = readParam("chorus", params, "depth") * 0.008;
  split.input.connect(delay);
  delay.connect(split.wet);
  lfo.connect(depth);
  depth.connect(delay.delayTime);
  lfo.start();
  oscillators.push(lfo);
  nodes.push(delay, lfo, depth);
  return { input: split.input, output: split.output };
}

function buildStage(
  ctx: BaseAudioContext,
  effect: EffectConfig,
  nodes: AudioNode[],
  oscillators: OscillatorNode[],
): Stage {
  switch (effect.type) {
    case "reverb":
      return buildReverb(ctx, effect.params, nodes);
    case "delay":
      return buildDelay(ctx, effect.params, nodes);
    case "compressor":
      return buildCompressor(ctx, effect.params, nodes);
    case "eq3":
      return buildEq3(ctx, effect.params, nodes);
    case "distortion":
      return buildDistortion(ctx, effect.params, nodes);
    case "chorus":
      return buildChorus(ctx, effect.params, nodes, oscillators);
  }
  // Unreachable for known EffectType values; keeps unknown runtime input safe.
  const bypass = ctx.createGain();
  nodes.push(bypass);
  return { input: bypass, output: bypass };
}

function disposeNodes(nodes: AudioNode[], oscillators: OscillatorNode[]): void {
  for (const oscillator of oscillators) {
    try {
      oscillator.stop();
    } catch {
      // Already stopped.
    }
    try {
      oscillator.disconnect();
    } catch {
      // Already disconnected.
    }
  }
  for (const node of nodes) {
    try {
      node.disconnect();
    } catch {
      // Already disconnected.
    }
  }
}

/**
 * Build a serial effect chain. `input`/`output` are the chain endpoints to
 * connect to the rest of the graph; call `dispose()` to stop oscillators and
 * disconnect every node.
 */
export function createEffectChain(
  ctx: BaseAudioContext,
  effects: EffectConfig[],
): { input: AudioNode; output: AudioNode; nodes: AudioNode[]; dispose: () => void } {
  const nodes: AudioNode[] = [];
  const oscillators: OscillatorNode[] = [];
  const stages: Stage[] = [];

  for (const effect of effects) {
    if (!effect.enabled) continue;
    stages.push(buildStage(ctx, effect, nodes, oscillators));
  }

  if (stages.length === 0) {
    const pass = ctx.createGain();
    nodes.push(pass);
    return { input: pass, output: pass, nodes, dispose: () => disposeNodes(nodes, oscillators) };
  }

  for (let index = 0; index < stages.length - 1; index += 1) {
    stages[index].output.connect(stages[index + 1].input);
  }

  return {
    input: stages[0].input,
    output: stages[stages.length - 1].output,
    nodes,
    dispose: () => disposeNodes(nodes, oscillators),
  };
}
