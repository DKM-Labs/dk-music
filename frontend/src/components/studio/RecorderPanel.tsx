import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Check, Loader2, Mic, Square } from "lucide-react";
import { MicRecorder, blobToWavFile, formatDuration } from "../../lib/recorder";

interface RecorderPanelProps {
  onRecorded: (file: File) => Promise<void>;
  className?: string;
}

const METER_BARS = 6;

/**
 * Compact microphone recorder: record/stop, elapsed time, live level meter,
 * blob preview and a WAV conversion step handed off via onRecorded.
 */
export function RecorderPanel({ onRecorded, className }: RecorderPanelProps) {
  const recorderRef = useRef<MicRecorder | null>(null);
  const startedAtRef = useRef(0);
  const meterRef = useRef<HTMLDivElement | null>(null);

  const [isRecording, setIsRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [name, setName] = useState("recording");
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const paintMeter = useCallback((level: number) => {
    const meter = meterRef.current;
    if (!meter) return;
    const normalized = Math.min(1, Math.max(0, level));
    const lit = Math.round(normalized * METER_BARS);
    for (let index = 0; index < meter.children.length; index++) {
      const bar = meter.children[index];
      if (!(bar instanceof HTMLElement)) continue;
      const active = index < lit;
      bar.style.backgroundColor = active ? "var(--color-accent)" : "var(--color-paper-3)";
      bar.style.opacity = active ? "1" : "0.55";
    }
    meter.setAttribute("aria-valuenow", String(Math.round(normalized * 100)));
  }, []);

  // Elapsed timer, driven from the wall clock rather than tick count.
  useEffect(() => {
    if (!isRecording) return;
    const id = window.setInterval(() => {
      setElapsed((performance.now() - startedAtRef.current) / 1000);
    }, 200);
    return () => window.clearInterval(id);
  }, [isRecording]);

  // Live level meter: the panel owns the rAF loop, the recorder samples the
  // analyser and forwards the level to the registered callback.
  useEffect(() => {
    if (!isRecording) return;
    const recorder = recorderRef.current;
    if (!recorder) return;

    recorder.setLevelCallback(paintMeter);
    let frame = 0;
    const tick = () => {
      recorder.getLevel();
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(frame);
      recorder.setLevelCallback(null);
      paintMeter(0);
    };
  }, [isRecording, paintMeter]);

  // Object URL for the recorded blob preview.
  useEffect(() => {
    if (!recordedBlob) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(recordedBlob);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [recordedBlob]);

  // Release the microphone and audio graph when the panel goes away.
  useEffect(() => {
    return () => {
      recorderRef.current?.dispose();
      recorderRef.current = null;
    };
  }, []);

  const handleRecord = async () => {
    if (busy) return;
    setError(null);
    const recorder = recorderRef.current ?? new MicRecorder();
    recorderRef.current = recorder;
    setBusy(true);
    setStatus("Starting microphone…");
    try {
      await recorder.start();
      startedAtRef.current = performance.now();
      setElapsed(0);
      setIsRecording(true);
      setStatus("Recording…");
    } catch (err) {
      setStatus(null);
      setError(err instanceof Error ? err.message : "Could not start recording.");
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    const recorder = recorderRef.current;
    if (!recorder || busy) return;
    setBusy(true);
    setStatus("Stopping…");
    try {
      const blob = await recorder.stop();
      const durationSec = (performance.now() - startedAtRef.current) / 1000;
      setElapsed(durationSec);
      setRecordedBlob(blob);
      setStatus(`Recorded ${formatDuration(durationSec)}. Preview it, then use it.`);
    } catch (err) {
      setStatus(null);
      setError(err instanceof Error ? err.message : "Could not stop the recording.");
    } finally {
      setIsRecording(false);
      setBusy(false);
    }
  };

  const handleToggle = async () => {
    if (isRecording) {
      await handleStop();
    } else {
      await handleRecord();
    }
  };

  const handleUseRecording = async () => {
    if (!recordedBlob || busy) return;
    setBusy(true);
    setError(null);
    setStatus("Converting to WAV…");
    try {
      const file = await blobToWavFile(recordedBlob, name.trim() || "recording");
      await onRecorded(file);
      setStatus(`Added ${file.name} to the project.`);
    } catch (err) {
      setStatus(null);
      setError(err instanceof Error ? err.message : "Could not convert the recording.");
    } finally {
      setBusy(false);
    }
  };

  const buttonLabel = isRecording ? "Stop recording" : "Start recording";

  return (
    <section
      aria-label="Voice recorder"
      className={`kiln-well flex flex-col gap-2 p-2.5 ${className ?? ""}`}
      style={{ backgroundColor: "var(--color-paper-2)" }}
    >
      <header className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Mic
            className="h-3.5 w-3.5"
            style={{ color: isRecording ? "var(--color-err)" : "var(--color-accent)" }}
            aria-hidden="true"
          />
          <span
            className="text-[11px] font-semibold uppercase tracking-wider"
            style={{ color: "var(--color-muted)" }}
          >
            Recorder
          </span>
          <span
            className="h-1.5 w-1.5 rounded-full"
            aria-hidden="true"
            style={{
              backgroundColor: isRecording ? "var(--color-err)" : "var(--color-paper-3)",
            }}
          />
        </div>
        <span
          className="kiln-figure text-[11px]"
          style={{ color: isRecording ? "var(--color-accent)" : "var(--color-muted)" }}
        >
          {formatDuration(elapsed)}
        </span>
      </header>

      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => void handleToggle()}
          disabled={busy}
          aria-label={buttonLabel}
          className={`${isRecording ? "kiln-btn-ghost" : "kiln-btn-ember"} shrink-0`}
          style={{ minWidth: 92 }}
        >
          {busy ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
          ) : isRecording ? (
            <Square className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <Mic className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          {isRecording ? "Stop" : "Record"}
        </button>

        <div
          ref={meterRef}
          className="flex h-6 flex-1 items-end gap-[3px]"
          role="meter"
          aria-label="Microphone input level"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={0}
        >
          {Array.from({ length: METER_BARS }, (_, index) => (
            <span
              key={index}
              aria-hidden="true"
              className="w-full rounded-sm"
              style={{
                height: `${28 + (index / (METER_BARS - 1)) * 72}%`,
                backgroundColor: "var(--color-paper-3)",
                opacity: 0.55,
              }}
            />
          ))}
        </div>
      </div>

      <input
        type="text"
        value={name}
        onChange={(event) => setName(event.target.value)}
        placeholder="recording"
        aria-label="Recording name"
        className="kiln-input w-full px-2 text-[11px]"
        style={{ minHeight: 28 }}
        disabled={isRecording}
      />

      {recordedBlob && previewUrl && (
        <div className="flex flex-col gap-1.5">
          <audio
            controls
            src={previewUrl}
            aria-label="Recording preview"
            className="h-8 w-full"
            style={{ colorScheme: "dark" }}
          />
          <button
            type="button"
            onClick={() => void handleUseRecording()}
            disabled={busy}
            aria-busy={busy}
            className="kiln-btn-ember w-full"
            style={{ minHeight: 30 }}
          >
            {busy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            Use recording
          </button>
        </div>
      )}

      {status && (
        <p
          role="status"
          className="text-[10px] leading-snug"
          style={{ color: "var(--color-muted)" }}
        >
          {status}
        </p>
      )}

      {error && (
        <p
          role="alert"
          className="flex items-start gap-1 text-[10px] leading-snug"
          style={{ color: "var(--color-err)" }}
        >
          <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" aria-hidden="true" />
          {error}
        </p>
      )}
    </section>
  );
}
