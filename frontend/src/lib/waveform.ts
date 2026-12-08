import { clipSourceUrl } from "../types/project";

/** Min/max sample pairs, one entry per horizontal pixel bucket. */
export interface WaveformPeaks {
  min: Float32Array;
  max: Float32Array;
}

const sampleCache = new Map<string, Promise<Float32Array>>();
const peakCache = new Map<string, WaveformPeaks>();
const MAX_PEAK_ENTRIES = 240;

let decodeContext: OfflineAudioContext | null = null;

function getDecodeContext(): OfflineAudioContext {
  if (!decodeContext) {
    // OfflineAudioContext can decode without a user gesture / audible output.
    decodeContext = new OfflineAudioContext(1, 1, 44100);
  }
  return decodeContext;
}

/**
 * Fetch + decode a clip source once and cache its mono mixdown by source path.
 * Concurrent callers share the same in-flight promise.
 */
export function loadWaveformSamples(source: string): Promise<Float32Array> {
  const cached = sampleCache.get(source);
  if (cached) return cached;

  const pending = (async () => {
    const res = await fetch(clipSourceUrl(source));
    if (!res.ok) throw new Error(`Could not load audio (${res.status})`);
    const data = await res.arrayBuffer();
    const buffer = await getDecodeContext().decodeAudioData(data);
    const channels = buffer.numberOfChannels;
    const length = buffer.length;
    const mono = new Float32Array(length);
    for (let c = 0; c < channels; c++) {
      const channel = buffer.getChannelData(c);
      for (let i = 0; i < length; i++) mono[i] += channel[i] / channels;
    }
    return mono;
  })();

  pending.catch(() => {
    sampleCache.delete(source);
  });
  sampleCache.set(source, pending);
  return pending;
}

/** Reduce samples to per-bucket min/max peaks. */
export function computePeaks(samples: Float32Array, buckets: number): WaveformPeaks {
  const count = Math.max(1, Math.floor(buckets));
  const min = new Float32Array(count);
  const max = new Float32Array(count);
  if (samples.length === 0) return { min, max };

  const chunk = samples.length / count;
  for (let b = 0; b < count; b++) {
    const start = Math.floor(b * chunk);
    const end = Math.min(samples.length, Math.max(start + 1, Math.floor((b + 1) * chunk)));
    let lo = 0;
    let hi = 0;
    for (let i = start; i < end; i++) {
      const v = samples[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    min[b] = lo;
    max[b] = hi;
  }
  return { min, max };
}

/** Peaks for a source at a given bucket count, cached by source + resolution. */
export async function getWaveformPeaks(
  source: string,
  buckets: number,
): Promise<WaveformPeaks> {
  const resolution = Math.max(1, Math.floor(buckets));
  const key = `${source}::${resolution}`;
  const cached = peakCache.get(key);
  if (cached) return cached;

  const samples = await loadWaveformSamples(source);
  const peaks = computePeaks(samples, resolution);
  peakCache.set(key, peaks);
  if (peakCache.size > MAX_PEAK_ENTRIES) {
    const oldest = peakCache.keys().next().value;
    if (oldest !== undefined) peakCache.delete(oldest);
  }
  return peaks;
}

/** Drop cached samples/peaks (all sources, or a single source). */
export function clearWaveformCache(source?: string): void {
  if (source === undefined) {
    sampleCache.clear();
    peakCache.clear();
    return;
  }
  sampleCache.delete(source);
  const prefix = `${source}::`;
  for (const key of Array.from(peakCache.keys())) {
    if (key.startsWith(prefix)) peakCache.delete(key);
  }
}
