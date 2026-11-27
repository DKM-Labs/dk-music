import { useEffect, useRef, useState } from "react";
import {
  BookmarkPlus,
  Music2,
  Pause,
  Play,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import { api } from "../api/client";
import type {
  ComposerState,
  Preset,
  SystemStatus,
  Track,
} from "../types/studio";

interface CenterStageProps {
  composer: ComposerState;
  onComposerChange: (patch: Partial<ComposerState>) => void;
  batchCount: number;
  onBatchCountChange: (count: number) => void;
  status: SystemStatus | null;
  presets: Preset[];
  activeTrack: Track | null;
  audioEl: HTMLAudioElement | null;
  isPlaying: boolean;
  onTogglePlay: () => void;
  onQueueJob: () => Promise<void>;
  onSavePreset: (name: string) => Promise<void>;
  onDeletePreset: (id: string) => Promise<void>;
  onOpenInspectorParams: () => void;
}

export function CenterStage({
  composer,
  onComposerChange,
  batchCount,
  onBatchCountChange,
  status,
  presets,
  activeTrack,
  audioEl,
  isPlaying,
  onTogglePlay,
  onQueueJob,
  onSavePreset,
  onDeletePreset,
  onOpenInspectorParams,
}: CenterStageProps) {
  const waveContainerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionsRef = useRef<RegionsPlugin | null>(null);
  const onRepaintRef = useRef((s: number, e: number) =>
    onComposerChange({ repainting_start: s, repainting_end: e }),
  );
  onRepaintRef.current = (s: number, e: number) =>
    onComposerChange({ repainting_start: s, repainting_end: e });

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");
  const [uploadNote, setUploadNote] = useState("");
  const [presetOpen, setPresetOpen] = useState(false);
  const [presetName, setPresetName] = useState("");
  const [uploadingSource, setUploadingSource] = useState(false);
  const [waveStatus, setWaveStatus] = useState<"loading" | "ready" | "error">("loading");
  const [waveRetryNonce, setWaveRetryNonce] = useState(0);

  const isAce = composer.engine_model === "ace_step";
  const repaintMode = isAce && composer.ace_route === "repaint";
  const needsSource = isAce && composer.ace_route !== "text2music";
  const repaintConfigRef = useRef({
    repaintMode,
    start: composer.repainting_start,
    end: composer.repainting_end,
  });
  repaintConfigRef.current = {
    repaintMode,
    start: composer.repainting_start,
    end: composer.repainting_end,
  };

  useEffect(() => {
    const container = waveContainerRef.current;
    if (!container || !activeTrack || !audioEl) {
      if (wsRef.current) {
        wsRef.current.destroy();
        wsRef.current = null;
      }
      return;
    }

    let cancelled = false;
    let ws: WaveSurfer | null = null;
    let regions: RegionsPlugin | null = null;

    const resolvedUrl = new URL(activeTrack.url, window.location.origin).href;
    if (audioEl.src !== resolvedUrl && audioEl.currentSrc !== resolvedUrl) {
      audioEl.src = resolvedUrl;
    }

    setWaveStatus("loading");

    const mountWaveform = () => {
      if (cancelled || !waveContainerRef.current) return;
      regions = RegionsPlugin.create();
      regionsRef.current = regions;

      ws = WaveSurfer.create({
        container: waveContainerRef.current,
        media: audioEl,
        url: resolvedUrl,
        duration: activeTrack.duration > 0 ? activeTrack.duration : undefined,
        waveColor: "rgba(255, 255, 255, 0.22)",
        progressColor: "#f97316",
        cursorColor: "#fb923c",
        barWidth: 2,
        barGap: 2,
        barRadius: 2,
        height: 88,
        normalize: true,
        plugins: [regions],
      });

      ws.on("ready", () => {
        if (cancelled || !ws || !regions) return;
        setWaveStatus("ready");
        const cfg = repaintConfigRef.current;
        if (cfg.repaintMode) {
          const dur = ws.getDuration() || activeTrack.duration || 10;
          const s = Math.max(0, Math.min(cfg.start, dur - 0.5));
          const e = Math.max(
            s + 0.5,
            Math.min(cfg.end > s ? cfg.end : s + 8, dur),
          );
          regions.clearRegions();
          regions.addRegion({
            id: "repaint-window",
            start: s,
            end: e,
            color: "rgba(249, 115, 22, 0.24)",
            drag: true,
            resize: true,
          });
        }
      });

      ws.on("error", (err) => {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === "AbortError") return;
        setWaveStatus("error");
      });

      regions.on("region-updated", (region) => {
        if (region.id === "repaint-window") {
          onRepaintRef.current(
            Math.round(region.start * 10) / 10,
            Math.round(region.end * 10) / 10,
          );
        }
      });

      wsRef.current = ws;
    };

    // If the container hasn't laid out its width yet, wait one animation frame
    let rafId = 0;
    if (container.clientWidth === 0) {
      rafId = window.requestAnimationFrame(mountWaveform);
    } else {
      mountWaveform();
    }

    return () => {
      cancelled = true;
      if (rafId) window.cancelAnimationFrame(rafId);
      if (ws) {
        ws.destroy();
      }
      wsRef.current = null;
      regionsRef.current = null;
    };
  }, [activeTrack?.id, activeTrack?.url, activeTrack?.duration, audioEl, waveRetryNonce]);

  useEffect(() => {
    const regions = regionsRef.current;
    const ws = wsRef.current;
    if (!regions || !ws) return;
    regions.clearRegions();
    if (repaintMode && activeTrack) {
      const dur = ws.getDuration() || activeTrack.duration || 10;
      const s = Math.max(0, Math.min(composer.repainting_start, dur - 0.5));
      const e = Math.max(
        s + 0.5,
        Math.min(composer.repainting_end > s ? composer.repainting_end : s + 8, dur),
      );
      regions.addRegion({
        id: "repaint-window",
        start: s,
        end: e,
        color: "rgba(249, 115, 22, 0.24)",
        drag: true,
        resize: true,
      });
    }
  }, [repaintMode, composer.repainting_start, composer.repainting_end, activeTrack?.id]);

  const handleQueue = async () => {
    setSubmitError("");
    setSubmitting(true);
    try {
      await onQueueJob();
    } catch (err) {
      setSubmitError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleSourceUpload = async (file: File | undefined) => {
    if (!file) return;
    setUploadingSource(true);
    setSubmitError("");
    setUploadNote("");
    try {
      const res = await api.uploadAudio(file);
      onComposerChange({ source_audio: res.path });
      if (res.converted) {
        setUploadNote(
          `Converted ${res.original_format.toUpperCase()} to WAV (${res.duration}s)`,
        );
      }
    } catch (err) {
      setSubmitError((err as Error).message);
    } finally {
      setUploadingSource(false);
    }
  };

  const insertTag = (tag: string) => {
    const base = composer.lyrics.trimEnd();
    onComposerChange({ lyrics: `${base ? `${base}\n` : ""}${tag}\n` });
  };

  return (
    <main className="flex-1 overflow-y-auto kiln-scroll min-w-0 min-h-0 p-4 sm:p-5 flex flex-col gap-4">
      {/* Upper Stage: Track Showcase & Waveform */}
      <section className="kiln-well p-4 sm:p-5 flex flex-col gap-3 shrink-0">
        {activeTrack ? (
          <>
            <div className="flex flex-col sm:flex-row sm:items-center gap-4">
              <div className="relative w-24 h-24 shrink-0">
                {activeTrack.cover_url ? (
                  <img
                    src={activeTrack.cover_url}
                    alt={activeTrack.title}
                    width={96}
                    height={96}
                    className="kiln-photo w-24 h-24 object-cover"
                  />
                ) : (
                  <div
                    className="kiln-photo w-24 h-24 flex items-center justify-center"
                    style={{ backgroundColor: "var(--color-paper-3)", color: "var(--color-muted)" }}
                  >
                    <Music2 className="w-6 h-6" />
                  </div>
                )}
              </div>

              <div className="flex-1 min-w-0 flex flex-col gap-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h1 className="kiln-display text-xl sm:text-2xl truncate">
                    {activeTrack.title}
                  </h1>
                  <button
                    type="button"
                    onClick={onTogglePlay}
                    className="kiln-btn-ember shrink-0"
                    style={{ minHeight: "36px" }}
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    {isPlaying ? "Pause" : "Play"}
                  </button>
                </div>

                <dl className="flex flex-wrap items-center gap-x-6 gap-y-1 text-xs">
                  <div className="flex items-baseline gap-1.5">
                    <dt style={{ color: "var(--color-muted)" }}>Length</dt>
                    <dd className="kiln-figure text-xs">{activeTrack.duration}s</dd>
                  </div>
                  <div className="flex items-baseline gap-1.5">
                    <dt style={{ color: "var(--color-muted)" }}>Sample rate</dt>
                    <dd className="kiln-figure text-xs">{activeTrack.sample_rate} Hz</dd>
                  </div>
                  <div className="flex items-baseline gap-1.5">
                    <dt style={{ color: "var(--color-muted)" }}>Channels</dt>
                    <dd className="kiln-figure text-xs">{activeTrack.channels}</dd>
                  </div>
                  {activeTrack.rtf != null && (
                    <div className="flex items-baseline gap-1.5">
                      <dt style={{ color: "var(--color-muted)" }}>Speed</dt>
                      <dd className="kiln-figure text-xs">{activeTrack.rtf}x RTF</dd>
                    </div>
                  )}
                </dl>
              </div>
            </div>

            <div
              className="rounded-xl p-3 relative min-h-[112px] flex flex-col justify-center"
              style={{ backgroundColor: "var(--color-paper)" }}
            >
              <div ref={waveContainerRef} className="w-full" />
              {waveStatus === "loading" && (
                <div
                  className="absolute inset-0 flex items-center justify-center text-xs pointer-events-none"
                  style={{ color: "var(--color-muted)" }}
                >
                  Rendering waveform...
                </div>
              )}
              {waveStatus === "error" && (
                <div
                  className="absolute inset-0 flex items-center justify-center gap-2 text-xs"
                  style={{ color: "var(--color-muted)" }}
                >
                  <span>Waveform failed to load.</span>
                  <button
                    type="button"
                    onClick={() => setWaveRetryNonce((n) => n + 1)}
                    className="underline"
                    style={{ color: "var(--color-accent)" }}
                  >
                    Retry
                  </button>
                </div>
              )}
              {repaintMode && (
                <div
                  className="mt-2 pt-2 border-t kiln-seam flex items-center gap-2 text-xs"
                  style={{ color: "var(--color-ink-2)" }}
                >
                  <Scissors className="w-3.5 h-3.5 shrink-0" />
                  <span>
                    Selection:{" "}
                    <span className="kiln-figure">
                      {composer.repainting_start}s – {composer.repainting_end}s
                    </span>{" "}
                    (drag or resize on waveform)
                  </span>
                </div>
              )}
            </div>
          </>
        ) : (
          <div className="py-8 text-center flex flex-col items-center gap-2">
            <h1 className="kiln-display text-xl">Ready to compose</h1>
            <p className="text-sm max-w-md" style={{ color: "var(--color-muted)" }}>
              Describe your sound and lyrics below, then generate a track.
            </p>
          </div>
        )}
      </section>

      {/* Lower Stage: Model-Agnostic Composer */}
      <section className="flex-1 min-h-0 flex flex-col gap-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex flex-wrap items-center gap-1.5">
            {presets.map((p) => (
              <div key={p.id} className="inline-flex items-center">
                <button
                  type="button"
                  onClick={() =>
                    onComposerChange({
                      style: p.style,
                      lyrics: p.lyrics,
                      ...(typeof p.params?.bpm === "number" ? { bpm: p.params.bpm } : {}),
                    })
                  }
                  className="kiln-btn-ghost px-3 text-xs"
                >
                  {p.name}
                </button>
                {!p.is_builtin && (
                  <button
                    type="button"
                    onClick={() => onDeletePreset(p.id)}
                    aria-label={`Delete preset ${p.name}`}
                    className="p-1 rounded-full opacity-60 hover:opacity-100"
                  >
                    <X className="w-3 h-3" />
                  </button>
                )}
              </div>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="kiln-btn-ghost px-3 text-xs"
          >
            <BookmarkPlus className="w-3.5 h-3.5" />
            Save preset
          </button>
        </div>

        {presetOpen && (
          <form
            className="kiln-well p-3 flex items-center gap-2"
            onSubmit={async (e) => {
              e.preventDefault();
              if (!presetName.trim()) return;
              await onSavePreset(presetName.trim());
              setPresetName("");
              setPresetOpen(false);
            }}
          >
            <input
              type="text"
              value={presetName}
              onChange={(e) => setPresetName(e.target.value)}
              placeholder="Preset name"
              className="kiln-input flex-1 px-3 py-1.5"
            />
            <button type="submit" className="kiln-btn-ember" style={{ minHeight: "34px" }}>
              Save
            </button>
          </form>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 shrink-0">
          <div className="md:col-span-2 flex flex-col gap-1.5">
            <label htmlFor="composer-style" className="text-xs font-medium" style={{ color: "var(--color-muted)" }}>
              {isAce && composer.ace_route === "cover-nofsq"
                ? "Style & instrumentation (optional for Direct cover)"
                : "Style & instrumentation"}
            </label>
            <textarea
              id="composer-style"
              rows={2}
              value={composer.style}
              onChange={(e) => onComposerChange({ style: e.target.value })}
              placeholder={
                isAce && composer.ace_route === "cover-nofsq"
                  ? "Optional — leave blank to keep source style"
                  : "indie pop, warm acoustic guitar, female vocals, 110 bpm"
              }
              className="kiln-input w-full p-3"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="composer-title" className="text-xs font-medium" style={{ color: "var(--color-muted)" }}>
              Track title
            </label>
            <input
              id="composer-title"
              type="text"
              value={composer.title}
              onChange={(e) => onComposerChange({ title: e.target.value })}
              placeholder="Optional"
              className="kiln-input w-full px-3 py-2"
            />
          </div>
        </div>

        <div className="flex-1 min-h-[160px] flex flex-col gap-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
            <label htmlFor="composer-lyrics" className="text-xs font-medium" style={{ color: "var(--color-muted)" }}>
              Lyrics & structure
            </label>
            <div className="flex flex-wrap gap-1.5">
              {["[verse]", "[chorus]", "[bridge]", "[instrumental]"].map((tag) => (
                <button
                  key={tag}
                  type="button"
                  onClick={() => insertTag(tag)}
                  className="kiln-btn-ghost px-2.5 text-xs"
                  style={{ minHeight: "28px" }}
                >
                  +{tag.slice(1, -1)}
                </button>
              ))}
            </div>
          </div>
          <textarea
            id="composer-lyrics"
            value={composer.lyrics}
            onChange={(e) => onComposerChange({ lyrics: e.target.value })}
            placeholder="[verse]..."
            className="kiln-input w-full flex-1 min-h-[140px] p-3 resize-none kiln-scroll"
          />
        </div>

        {needsSource && !composer.source_audio.trim() && (
          <div className="kiln-well p-3 flex flex-wrap items-center justify-between gap-3 shrink-0">
            <span className="text-xs">
              Selected mode requires a source audio file (MP3, WAV, FLAC, M4A, or OGG).
            </span>
            <div className="flex items-center gap-2">
              {activeTrack && (
                <button
                  type="button"
                  onClick={() => onComposerChange({ source_audio: `outputs/${activeTrack.filename}` })}
                  className="kiln-btn-ghost text-xs"
                >
                  Use {activeTrack.title}
                </button>
              )}
              <label className="kiln-btn-ember cursor-pointer" style={{ minHeight: "34px" }}>
                <Upload className="w-3.5 h-3.5" />
                {uploadingSource ? "Converting..." : "Upload audio"}
                <input
                  type="file"
                  accept="audio/*,.mp3,.wav,.flac,.ogg,.opus,.m4a,.aac,.wma,.webm,.mp4"
                  className="hidden"
                  onChange={(e) => handleSourceUpload(e.target.files?.[0])}
                />
              </label>
            </div>
          </div>
        )}

        {uploadNote && (
          <div className="kiln-well px-3 py-2 text-xs" style={{ color: "var(--color-ink-2)" }}>
            {uploadNote}
          </div>
        )}

        {submitError && (
          <div
            className="kiln-well px-3 py-2 text-xs"
            style={{ color: "var(--color-err)" }}
          >
            {submitError}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t kiln-seam shrink-0">
          <button
            type="button"
            onClick={onOpenInspectorParams}
            className="kiln-btn-ghost text-xs"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Parameters
          </button>

          <div className="flex flex-wrap items-center gap-3">
            <div
              className="flex items-center gap-1"
              role="group"
              aria-label="Number of songs to generate"
              title="Queue multiple variations using the same prompt and distinct seeds"
            >
              <span className="text-xs mr-1" style={{ color: "var(--color-muted)" }}>
                Takes
              </span>
              {[1, 2, 3, 4].map((n) => (
                <button
                  key={n}
                  type="button"
                  aria-pressed={batchCount === n}
                  onClick={() => onBatchCountChange(n)}
                  className="kiln-btn-ghost px-2.5 text-xs kiln-figure"
                  style={{ minHeight: "34px" }}
                >
                  {n}x
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={submitting || !status?.ready}
              onClick={handleQueue}
              className="kiln-btn-ember px-6"
              style={{ minHeight: "42px" }}
            >
              <Sparkles className="w-4 h-4" />
              {submitting
                ? batchCount > 1
                  ? `Queueing ${batchCount}...`
                  : "Queueing..."
                : batchCount > 1
                  ? `Generate ${batchCount} tracks`
                  : "Generate track"}
            </button>
          </div>
        </div>
      </section>
    </main>
  );
}
