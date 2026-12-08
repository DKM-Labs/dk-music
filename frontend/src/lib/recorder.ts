/**
 * Microphone recording and WAV encoding, framework-free.
 *
 * MicRecorder wraps getUserMedia + MediaRecorder + an AnalyserNode for level
 * metering. Callers drive level sampling themselves (for example from a
 * requestAnimationFrame loop) through getLevel(); an optional callback set
 * with setLevelCallback receives every sampled level.
 */

const MIME_CANDIDATES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg",
  "audio/mp4",
] as const;

function describeMicError(error: unknown): string {
  if (error instanceof DOMException) {
    switch (error.name) {
      case "NotAllowedError":
      case "SecurityError":
        return "Microphone access was denied. Allow microphone permission for this site and try again.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No microphone was found. Connect an input device and try again.";
      case "NotReadableError":
      case "TrackStartError":
        return "The microphone is already in use by another application.";
      case "OverconstrainedError":
        return "The requested microphone settings are not supported by this device.";
      default:
        return `Could not access the microphone (${error.name}): ${error.message}`;
    }
  }
  if (error instanceof Error) {
    return `Could not access the microphone: ${error.message}`;
  }
  return "Could not access the microphone.";
}

function pickMimeType(): string | null {
  if (typeof MediaRecorder === "undefined") return null;
  for (const candidate of MIME_CANDIDATES) {
    if (MediaRecorder.isTypeSupported(candidate)) return candidate;
  }
  return null;
}

export class MicRecorder {
  private recorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private context: AudioContext | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private analyser: AnalyserNode | null = null;
  private sink: GainNode | null = null;
  private levelBuffer: Float32Array<ArrayBuffer> | null = null;
  private levelCallback: ((level: number) => void) | null = null;
  private chunks: Blob[] = [];
  private stopPromise: Promise<Blob> | null = null;
  private stopResolver: ((blob: Blob) => void) | null = null;
  private stopRejecter: ((error: Error) => void) | null = null;
  private disposed = false;

  get isRecording(): boolean {
    return this.recorder !== null && this.recorder.state === "recording";
  }

  async start(): Promise<void> {
    if (this.isRecording) return;
    if (this.disposed) {
      throw new Error("This recorder has been disposed and can no longer be used.");
    }
    if (typeof MediaRecorder === "undefined") {
      throw new Error(
        "MediaRecorder is not supported in this browser. Try a recent version of Chrome, Edge, Firefox or Safari.",
      );
    }
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "Microphone recording is not supported in this browser (getUserMedia is unavailable). A secure context (HTTPS or localhost) is required.",
      );
    }
    if (typeof AudioContext === "undefined") {
      throw new Error("The Web Audio API is not supported in this browser.");
    }

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      throw new Error(describeMicError(error));
    }

    if (this.disposed) {
      for (const track of stream.getTracks()) track.stop();
      throw new Error("This recorder was disposed while starting.");
    }

    try {
      this.stream = stream;
      const context = new AudioContext();
      this.context = context;
      if (context.state === "suspended") {
        await context.resume().catch(() => undefined);
      }
      if (this.disposed) {
        throw new Error("This recorder was disposed while starting.");
      }

      const source = context.createMediaStreamSource(stream);
      const analyser = context.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.6;
      // Analyser -> zero-gain sink keeps the graph pulling without monitoring
      // the microphone through the speakers (which would cause feedback).
      const sink = context.createGain();
      sink.gain.value = 0;
      source.connect(analyser);
      analyser.connect(sink);
      sink.connect(context.destination);

      this.source = source;
      this.analyser = analyser;
      this.sink = sink;
      this.levelBuffer = new Float32Array(analyser.fftSize);

      const mimeType = pickMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      this.chunks = [];
      this.stopPromise = null;
      recorder.ondataavailable = (event: BlobEvent) => {
        if (event.data.size > 0) this.chunks.push(event.data);
      };
      recorder.onerror = (event: Event) => {
        const message =
          event instanceof ErrorEvent && event.message
            ? event.message
            : "The browser could not continue recording.";
        this.failRecording(new Error(message));
      };
      recorder.onstop = () => this.handleStopped(recorder);

      this.recorder = recorder;
      recorder.start();
    } catch (error) {
      this.recorder = null;
      this.releaseResources();
      throw new Error(
        `Could not start recording: ${error instanceof Error ? error.message : "unknown error"}`,
      );
    }
  }

  async stop(): Promise<Blob> {
    if (this.stopPromise) return this.stopPromise;
    const recorder = this.recorder;
    if (!recorder || recorder.state === "inactive") {
      throw new Error("MicRecorder is not recording.");
    }

    const promise = new Promise<Blob>((resolve, reject) => {
      this.stopResolver = resolve;
      this.stopRejecter = reject;
    });
    this.stopPromise = promise;

    try {
      recorder.stop();
    } catch (error) {
      this.rejectStop(error instanceof Error ? error : new Error(String(error)));
    }

    return promise;
  }

  /**
   * Current input level, 0..1, derived from the analyser's time-domain signal.
   * When a level callback is registered it also receives this value, so the
   * caller's polling loop (rAF/interval) drives both.
   */
  getLevel(): number {
    const analyser = this.analyser;
    const buffer = this.levelBuffer;
    let level = 0;

    if (analyser && buffer) {
      analyser.getFloatTimeDomainData(buffer);
      let sumSquares = 0;
      for (let i = 0; i < buffer.length; i++) {
        const sample = buffer[i];
        sumSquares += sample * sample;
      }
      const rms = Math.sqrt(sumSquares / buffer.length);
      if (rms > 0) {
        const db = 20 * Math.log10(rms);
        level = Math.min(1, Math.max(0, (db + 60) / 60));
      }
    }

    this.levelCallback?.(level);
    return level;
  }

  setLevelCallback(callback: ((level: number) => void) | null): void {
    this.levelCallback = callback;
  }

  dispose(): void {
    this.disposed = true;
    this.levelCallback = null;

    const recorder = this.recorder;
    this.recorder = null;
    if (recorder && recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // Already stopped by the browser.
      }
    }

    const rejecter = this.stopRejecter;
    this.stopResolver = null;
    this.stopRejecter = null;
    this.stopPromise = null;
    this.chunks = [];
    this.releaseResources();
    rejecter?.(new Error("The recorder was disposed."));
  }

  private handleStopped(recorder: MediaRecorder): void {
    const type = recorder.mimeType || "audio/webm";
    const blob = new Blob(this.chunks, { type });
    this.chunks = [];

    const resolve = this.stopResolver;
    this.stopResolver = null;
    this.stopRejecter = null;

    if (this.recorder === recorder) this.recorder = null;
    this.releaseResources();
    resolve?.(blob);
  }

  private failRecording(error: Error): void {
    if (this.recorder && this.recorder.state !== "inactive") {
      try {
        this.recorder.stop();
      } catch {
        // Already stopped by the browser.
      }
    }
    this.recorder = null;
    this.releaseResources();
    this.rejectStop(error);
  }

  private rejectStop(error: Error): void {
    const reject = this.stopRejecter;
    this.stopResolver = null;
    this.stopRejecter = null;
    reject?.(error);
  }

  private releaseResources(): void {
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    if (this.source) {
      this.source.disconnect();
      this.source = null;
    }
    if (this.analyser) {
      this.analyser.disconnect();
      this.analyser = null;
    }
    if (this.sink) {
      this.sink.disconnect();
      this.sink = null;
    }
    this.levelBuffer = null;

    const context = this.context;
    this.context = null;
    if (context && context.state !== "closed") {
      void context.close().catch(() => undefined);
    }
  }
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

/** Encode interleaved PCM16 into a minimal RIFF/WAVE container. */
function encodeWavPcm16(channels: readonly Float32Array[], sampleRate: number): ArrayBuffer {
  const channelCount = Math.max(1, channels.length);
  const frameCount = channels[0]?.length ?? 0;
  const bytesPerSample = 2;
  const blockAlign = channelCount * bytesPerSample;
  const dataSize = frameCount * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // fmt chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, channelCount, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true); // byte rate
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let frame = 0; frame < frameCount; frame++) {
    for (let channel = 0; channel < channelCount; channel++) {
      const samples = channels[channel] ?? channels[0];
      const sample = Math.max(-1, Math.min(1, samples[frame]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += bytesPerSample;
    }
  }

  return buffer;
}

/**
 * Decode a recorded blob and re-encode it as a PCM16 WAV file. Mono sources
 * stay mono; anything with two or more channels is written as stereo.
 */
export async function blobToWavFile(blob: Blob, name: string): Promise<File> {
  if (blob.size === 0) {
    throw new Error("The recording is empty, so there is nothing to convert.");
  }

  let decoded: AudioBuffer;
  try {
    const bytes = await blob.arrayBuffer();
    // OfflineAudioContext decodes without requiring a user gesture or output.
    const context = new OfflineAudioContext(1, 1, 44100);
    decoded = await context.decodeAudioData(bytes);
  } catch (error) {
    throw new Error(
      `Could not decode the recording: ${error instanceof Error ? error.message : "unsupported audio format"}`,
    );
  }

  const channelCount = Math.min(2, decoded.numberOfChannels);
  const channels: Float32Array[] = [];
  for (let channel = 0; channel < channelCount; channel++) {
    channels.push(decoded.getChannelData(channel));
  }

  const wav = encodeWavPcm16(channels, decoded.sampleRate);
  return new File([wav], `${name}.wav`, { type: "audio/wav" });
}

/** Format seconds as m:ss (minutes are not wrapped at 60). */
export function formatDuration(sec: number): string {
  const safe = Number.isFinite(sec) && sec > 0 ? sec : 0;
  const total = Math.floor(safe);
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}
