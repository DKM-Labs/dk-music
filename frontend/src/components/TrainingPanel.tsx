import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  Download,
  Library,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Sliders,
  Square,
  Terminal,
  Trash2,
  Upload,
  Wrench,
  X,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { trainingApi } from "../api/trainingClient";
import type { Track } from "../types/studio";
import type {
  DatasetSample,
  LossPoint,
  TrainAdapter,
  TrainDataset,
  TrainingEnvironment,
  TrainRun,
  TrainRunRequest,
} from "../types/training";

interface TrainingPanelProps {
  recentTracks: Track[];
  activeLoraPath: string;
  onUseAdapter: (path: string) => void;
}

const DEFAULT_CONFIG: Omit<TrainRunRequest, "dataset_name" | "run_name"> = {
  checkpoint: "acestep-v15-xl-turbo",
  adapter_type: "lora",
  rank: 64,
  alpha: 128,
  dropout: 0.1,
  attention_type: "both",
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"],
  learning_rate: 1e-4,
  epochs: 100,
  batch_size: 1,
  gradient_accumulation: 4,
  warmup_steps: 50,
  save_every: 25,
  optimizer_type: "adamw8bit",
  scheduler_type: "cosine",
  cfg_ratio: 0.15,
  gradient_checkpointing: true,
  offload_encoder: true,
  max_duration: 240,
  seed: 42,
  force_preprocess: false,
};

function statusStyle(status: string): { color: string; label: string } {
  switch (status) {
    case "preprocessing":
      return { color: "var(--color-accent)", label: "Preprocessing" };
    case "running":
      return { color: "var(--color-accent)", label: "Training" };
    case "queued":
      return { color: "var(--color-muted)", label: "Queued" };
    case "completed":
      return { color: "var(--color-ok)", label: "Done" };
    case "failed":
      return { color: "var(--color-err)", label: "Failed" };
    case "stopped":
      return { color: "var(--color-muted)", label: "Stopped" };
    default:
      return { color: "var(--color-muted)", label: status };
  }
}

function LossSparkline({ points }: { points: LossPoint[] }) {
  if (points.length < 2) return null;
  const w = 260;
  const h = 38;
  const pad = 3;
  const losses = points.map((p) => p.loss);
  const minL = Math.min(...losses);
  const maxL = Math.max(...losses);
  const span = Math.max(1e-6, maxL - minL);
  const coords = points
    .map((p, i) => {
      const x = pad + (i / (points.length - 1)) * (w - pad * 2);
      const y = h - pad - ((p.loss - minL) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full h-9 rounded"
      style={{ backgroundColor: "var(--color-paper)" }}
      aria-label="Training loss curve"
      role="img"
    >
      <polyline
        fill="none"
        stroke="var(--color-accent)"
        strokeWidth="1.6"
        strokeLinejoin="round"
        strokeLinecap="round"
        points={coords}
      />
    </svg>
  );
}

function SampleEditorRow({
  sample,
  onSave,
  onDelete,
}: {
  sample: DatasetSample;
  onSave: (patch: Partial<DatasetSample>) => Promise<void>;
  onDelete: () => Promise<void>;
}) {
  const [expanded, setExpanded] = useState(false);
  const [caption, setCaption] = useState(sample.caption);
  const [lyrics, setLyrics] = useState(sample.lyrics);
  const [bpm, setBpm] = useState(sample.bpm ? String(sample.bpm) : "");
  const [keyscale, setKeyscale] = useState(sample.keyscale || "");
  const [language, setLanguage] = useState(sample.language || "en");
  const [inst, setInst] = useState(sample.is_instrumental);
  const [saving, setSaving] = useState(false);

  // Re-sync only when the server values change: polling replaces the sample
  // object every 1.5s and must not wipe edits in progress.
  useEffect(() => {
    setCaption(sample.caption);
    setLyrics(sample.lyrics);
    setBpm(sample.bpm != null ? String(sample.bpm) : "");
    setKeyscale(sample.keyscale || "");
    setLanguage(sample.language || "en");
    setInst(sample.is_instrumental);
  }, [
    sample.filename,
    sample.caption,
    sample.lyrics,
    sample.bpm,
    sample.keyscale,
    sample.language,
    sample.is_instrumental,
  ]);

  return (
    <div
      className="rounded-lg p-2 flex flex-col gap-2"
      style={{ backgroundColor: "var(--color-paper)" }}
    >
      <div className="flex items-center gap-1.5 min-w-0">
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          aria-expanded={expanded}
          className="flex items-center gap-1.5 min-w-0 flex-1 text-left cursor-pointer"
        >
          {expanded ? (
            <ChevronDown className="w-3 h-3 shrink-0" style={{ color: "var(--color-muted)" }} />
          ) : (
            <ChevronRight className="w-3 h-3 shrink-0" style={{ color: "var(--color-muted)" }} />
          )}
          <span className="text-xs font-medium truncate">{sample.filename}</span>
        </button>

        <span className="kiln-figure text-[10px] shrink-0" style={{ color: "var(--color-muted)" }}>
          {sample.duration > 0 ? `${Math.round(sample.duration)}s` : "—"}
        </span>

        {sample.preprocessed && (
          <span
            className="text-[10px] font-medium px-1.5 py-0.5 rounded-full shrink-0"
            style={{
              color: "var(--color-ok)",
              backgroundColor: "color-mix(in oklab, var(--color-ok) 16%, transparent)",
            }}
          >
            .pt
          </span>
        )}

        <button
          type="button"
          onClick={onDelete}
          aria-label={`Remove ${sample.filename}`}
          className="p-1 rounded hover:bg-white/5 cursor-pointer"
          style={{ color: "var(--color-muted)" }}
        >
          <Trash2 className="w-3 h-3" />
        </button>
      </div>

      {!expanded && sample.caption && (
        <p className="text-[11px] truncate pl-4" style={{ color: "var(--color-muted)" }}>
          {sample.caption}
        </p>
      )}

      {expanded && (
        <div className="flex flex-col gap-2 pt-1.5 border-t kiln-seam">
          <div>
            <label className="block text-[10px] mb-1" style={{ color: "var(--color-muted)" }}>
              Style caption
            </label>
            <textarea
              rows={2}
              value={caption}
              onChange={(e) => setCaption(e.target.value)}
              placeholder="Genre, vocals, instruments, mood..."
              aria-label="Style caption"
              className="kiln-input w-full p-2 text-xs"
            />
          </div>

          <div className="flex items-center justify-between gap-2">
            <label className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer">
              <input
                type="checkbox"
                checked={inst}
                onChange={(e) => setInst(e.target.checked)}
                className="accent-[var(--color-accent)]"
              />
              Instrumental
            </label>
            <input
              type="text"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              placeholder="en"
              aria-label="Language"
              className="kiln-input w-14 px-2 py-1 text-[11px] text-center"
            />
          </div>

          {!inst && (
            <div>
              <label className="block text-[10px] mb-1" style={{ color: "var(--color-muted)" }}>
                Lyrics
              </label>
              <textarea
                rows={3}
                value={lyrics}
                onChange={(e) => setLyrics(e.target.value)}
                placeholder="[verse] ..."
                aria-label="Lyrics"
                className="kiln-input kiln-mono w-full p-2 text-[11px]"
              />
            </div>
          )}

          <div className="grid grid-cols-2 gap-1.5">
            <input
              type="number"
              value={bpm}
              onChange={(e) => setBpm(e.target.value)}
              placeholder="BPM"
              aria-label="BPM"
              className="kiln-input px-2 py-1 text-[11px]"
            />
            <input
              type="text"
              value={keyscale}
              onChange={(e) => setKeyscale(e.target.value)}
              placeholder="Key (e.g. C minor)"
              aria-label="Key"
              className="kiln-input px-2 py-1 text-[11px]"
            />
          </div>

          <button
            type="button"
            disabled={saving}
            onClick={async () => {
              setSaving(true);
              try {
                await onSave({
                  caption,
                  lyrics: inst ? "[Instrumental]" : lyrics,
                  bpm: bpm ? parseInt(bpm, 10) : null,
                  keyscale,
                  language: language || "en",
                  is_instrumental: inst,
                });
                setExpanded(false);
              } catch {
                // The panel-level error banner reports the failure; keep the editor open.
              } finally {
                setSaving(false);
              }
            }}
            className="kiln-btn-ghost text-xs w-full"
            style={{ minHeight: "28px" }}
          >
            {saving ? "Saving..." : "Save sample metadata"}
          </button>
        </div>
      )}
    </div>
  );
}

function RunCard({
  run,
  activeLoraPath,
  onStop,
  onDelete,
  onUseAdapter,
}: {
  run: TrainRun;
  activeLoraPath: string;
  onStop: () => void;
  onDelete: () => void;
  onUseAdapter: (path: string) => void;
}) {
  const [logsOpen, setLogsOpen] = useState(false);
  const logsRef = useRef<HTMLDivElement>(null);
  const badge = statusStyle(run.status);
  const isActive = run.status === "queued" || run.status === "preprocessing" || run.status === "running";
  const pct =
    run.max_epochs > 0 ? Math.min(100, Math.round((run.epoch / run.max_epochs) * 100)) : 0;
  const isApplied = Boolean(run.output_adapter && activeLoraPath === run.output_adapter);

  useEffect(() => {
    if (logsOpen && logsRef.current) {
      logsRef.current.scrollTop = logsRef.current.scrollHeight;
    }
  }, [run.log_lines.length, logsOpen]);

  return (
    <div className="kiln-well p-3 flex flex-col gap-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold truncate">{run.name}</span>
        <div className="flex items-center gap-1.5 shrink-0">
          <span
            className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase px-2 py-0.5 rounded-full"
            style={{
              color: badge.color,
              backgroundColor: `color-mix(in oklab, ${badge.color} 15%, transparent)`,
            }}
          >
            {isActive && <Loader2 className="w-2.5 h-2.5 animate-spin" />}
            {badge.label}
          </span>
          {isActive ? (
            <button
              type="button"
              onClick={onStop}
              title="Stop training"
              aria-label={`Stop training run ${run.name}`}
              className="p-1 rounded hover:bg-white/5 cursor-pointer"
              style={{ color: "var(--color-err)" }}
            >
              <Square className="w-3 h-3 fill-current" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onDelete}
              title="Delete run"
              aria-label={`Delete training run ${run.name}`}
              className="p-1 rounded hover:bg-white/5 cursor-pointer"
              style={{ color: "var(--color-muted)" }}
            >
              <Trash2 className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-1 text-[11px]" style={{ color: "var(--color-muted)" }}>
        <span>
          Ep{" "}
          <strong className="kiln-figure" style={{ color: "var(--color-ink-2)" }}>
            {run.epoch}/{run.max_epochs}
          </strong>
        </span>
        <span>
          Step{" "}
          <strong className="kiln-figure" style={{ color: "var(--color-ink-2)" }}>
            {run.step}
          </strong>
        </span>
        <span className="text-right">
          Loss{" "}
          <strong className="kiln-figure" style={{ color: "var(--color-accent)" }}>
            {run.loss != null ? run.loss.toFixed(4) : "—"}
          </strong>
        </span>
      </div>

      <div
        className="w-full h-1.5 rounded-full overflow-hidden"
        style={{ backgroundColor: "var(--color-paper)" }}
        role="progressbar"
        aria-label={`${run.name} progress`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={isActive ? pct : run.status === "completed" ? 100 : pct}
      >
        <div
          className="h-full kiln-heat-bar transition-all duration-300"
          style={{ width: `${isActive ? Math.max(4, pct) : run.status === "completed" ? 100 : pct}%` }}
        />
      </div>

      {run.loss_history && run.loss_history.length > 1 && (
        <LossSparkline points={run.loss_history} />
      )}

      {run.error && (
        <div className="flex items-start gap-1.5 text-[11px]" style={{ color: "var(--color-err)" }}>
          <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span className="break-words">{run.error}</span>
        </div>
      )}

      {run.status === "completed" && run.output_adapter && (
        <button
          type="button"
          onClick={() => onUseAdapter(run.output_adapter)}
          className={isApplied ? "kiln-btn-ghost w-full text-xs" : "kiln-btn-ember w-full text-xs"}
          style={{ minHeight: "32px" }}
        >
          <Zap className="w-3.5 h-3.5" />
          {isApplied ? "Active in Parameters" : "Load Adapter & Switch to Parameters"}
        </button>
      )}

      <button
        type="button"
        onClick={() => setLogsOpen((o) => !o)}
        aria-expanded={logsOpen}
        className="inline-flex items-center gap-1 text-[10px] self-start cursor-pointer"
        style={{ color: "var(--color-muted)" }}
      >
        <Terminal className="w-3 h-3" />
        {logsOpen ? "Hide logs" : `Show logs (${run.log_lines.length})`}
      </button>

      {logsOpen && (
        <div
          ref={logsRef}
          className="rounded-lg p-2 kiln-mono text-[10px] max-h-40 overflow-y-auto kiln-scroll whitespace-pre-wrap break-all leading-relaxed"
          style={{ backgroundColor: "var(--color-paper)", color: "var(--color-ink-2)" }}
        >
          {run.log_lines.length > 0 ? run.log_lines.slice(-80).join("\n") : "Waiting for output..."}
        </div>
      )}
    </div>
  );
}

export function TrainingPanel({
  recentTracks,
  activeLoraPath,
  onUseAdapter,
}: TrainingPanelProps) {
  const [env, setEnv] = useState<TrainingEnvironment | null>(null);
  const [datasets, setDatasets] = useState<TrainDataset[]>([]);
  const [runs, setRuns] = useState<TrainRun[]>([]);
  const [adapters, setAdapters] = useState<TrainAdapter[]>([]);
  const [error, setError] = useState("");
  const [infoMsg, setInfoMsg] = useState("");

  const [newDsName, setNewDsName] = useState("");
  const [creatingDs, setCreatingDs] = useState(false);
  const [selectedDsName, setSelectedDsName] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [libraryPickerOpen, setLibraryPickerOpen] = useState(false);
  const [selectedTrackIds, setSelectedTrackIds] = useState<Set<string>>(new Set());
  const [importingTracks, setImportingTracks] = useState(false);

  const [runName, setRunName] = useState("my-style-lora");
  const [cfg, setCfg] = useState(DEFAULT_CONFIG);
  const [launching, setLaunching] = useState(false);
  const [deletingAdapter, setDeletingAdapter] = useState<string | null>(null);
  const [setupOpen, setSetupOpen] = useState(false);
  const [showSetupLogs, setShowSetupLogs] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const selectedDataset = useMemo(
    () => datasets.find((d) => d.name === selectedDsName) ?? null,
    [datasets, selectedDsName],
  );

  // Keep the selection valid when the dataset list changes (polling or deletes).
  useEffect(() => {
    setSelectedDsName((prev) =>
      prev && datasets.some((d) => d.name === prev) ? prev : (datasets[0]?.name ?? null),
    );
  }, [datasets]);

  // Reset the library picker on dataset switch so tracks selected for one
  // dataset are not imported into another.
  useEffect(() => {
    setSelectedTrackIds(new Set());
    setLibraryPickerOpen(false);
  }, [selectedDsName]);

  const refreshAll = useCallback(async () => {
    try {
      const [e, ds, rv, ad] = await Promise.all([
        trainingApi.getEnvironment(),
        trainingApi.listDatasets(),
        trainingApi.listRuns(),
        trainingApi.listAdapters(),
      ]);
      setEnv(e);
      setDatasets(ds);
      setRuns(rv);
      setAdapters(ad);
    } catch (err) {
      setError((err as Error).message);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  // Poll while setup task or training run is active
  const setupRunning = env?.setup_task?.status === "running";
  const hasActiveRun = runs.some((r) =>
    ["queued", "preprocessing", "running"].includes(r.status),
  );

  useEffect(() => {
    if (!setupRunning && !hasActiveRun) return;
    let cancelled = false;
    let inFlight = false;
    const tick = async () => {
      // Guard against overlapping polls when a request takes longer than 1.5s.
      if (inFlight) return;
      inFlight = true;
      try {
        if (setupRunning) {
          const nextEnv = await trainingApi.getEnvironment();
          if (!cancelled) setEnv(nextEnv);
        }
        if (hasActiveRun) {
          const [rv, ad, ds] = await Promise.all([
            trainingApi.listRuns(),
            trainingApi.listAdapters(),
            trainingApi.listDatasets(),
          ]);
          if (!cancelled) {
            setRuns(rv);
            setAdapters(ad);
            setDatasets(ds);
          }
        }
      } catch {
        // ignore transient poll failures
      } finally {
        inFlight = false;
      }
    };
    const id = window.setInterval(tick, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [setupRunning, hasActiveRun]);

  const updateCfg = (patch: Partial<typeof cfg>) => setCfg((prev) => ({ ...prev, ...patch }));

  const handleSelectCheckpoint = (variantId: string) => {
    const info = env?.variants.find((v) => v.id === variantId);
    // Keep shift / steps undefined until the variant metadata is loaded so the
    // backend fills them from the checkpoint's HF_VARIANTS entry.
    updateCfg({
      checkpoint: variantId,
      shift: info?.shift,
      num_inference_steps: info?.steps,
    });
  };

  const handleCreateDataset = async () => {
    const trimmed = newDsName.trim();
    if (!trimmed) return;
    setCreatingDs(true);
    setError("");
    try {
      const ds = await trainingApi.createDataset(trimmed);
      setDatasets((prev) => [ds, ...prev.filter((x) => x.name !== ds.name)]);
      setSelectedDsName(ds.name);
      setNewDsName("");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setCreatingDs(false);
    }
  };

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || !selectedDataset) return;
    setUploading(true);
    setError("");
    try {
      for (const file of Array.from(files)) {
        const latest = await trainingApi.uploadDatasetAudio(selectedDataset.name, file);
        // Keep successful uploads visible even if a later file fails.
        setDatasets((prev) => prev.map((d) => (d.name === latest.name ? latest : d)));
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleImportLibrary = async () => {
    if (!selectedDataset || selectedTrackIds.size === 0) return;
    setImportingTracks(true);
    setError("");
    try {
      const updated = await trainingApi.importLibraryTracks(
        selectedDataset.name,
        Array.from(selectedTrackIds),
      );
      setDatasets((prev) => prev.map((d) => (d.name === updated.name ? updated : d)));
      setSelectedTrackIds(new Set());
      setLibraryPickerOpen(false);
      setInfoMsg(`Imported tracks into '${updated.name}' with style captions & lyrics.`);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setImportingTracks(false);
    }
  };

  const handleStartRun = async () => {
    if (!selectedDataset) {
      setError("Create and select a dataset first.");
      return;
    }
    setLaunching(true);
    setError("");
    setInfoMsg("");
    try {
      const run = await trainingApi.startRun({
        dataset_name: selectedDataset.name,
        run_name: runName.trim() || `lora_${Date.now()}`,
        ...cfg,
      });
      setRuns((prev) => [run, ...prev]);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLaunching(false);
    }
  };

  const trainerReady = Boolean(env?.repo_installed && env?.venv_ready);
  const selectedCkptInstalled = Boolean(env?.installed_variants?.[cfg.checkpoint]);
  const envReady = Boolean(trainerReady && env?.core_ready && selectedCkptInstalled);
  const canStart =
    !launching &&
    !hasActiveRun &&
    Boolean(selectedDataset && selectedDataset.tracks > 0) &&
    envReady;

  return (
    <div className="flex flex-col gap-5">
      {error && (
        <div
          className="rounded-lg px-3 py-2 text-xs flex items-start gap-2"
          style={{
            backgroundColor: "color-mix(in oklab, var(--color-err) 15%, transparent)",
            color: "var(--color-err)",
          }}
        >
          <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span className="flex-1 break-words">{error}</span>
          <button
            type="button"
            onClick={() => setError("")}
            aria-label="Dismiss error"
            className="shrink-0 cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {infoMsg && (
        <div
          className="rounded-lg px-3 py-2 text-xs flex items-start gap-2"
          style={{
            backgroundColor: "color-mix(in oklab, var(--color-ok) 14%, transparent)",
            color: "var(--color-ok)",
          }}
        >
          <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span className="flex-1">{infoMsg}</span>
          <button
            type="button"
            onClick={() => setInfoMsg("")}
            aria-label="Dismiss message"
            className="shrink-0 cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* 1. Trainer Environment & Checkpoints */}
      <div className="kiln-well p-3 flex flex-col gap-2.5">
        <div className="flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setSetupOpen((o) => !o)}
            aria-expanded={setupOpen}
            className="flex items-center gap-1.5 text-xs font-semibold cursor-pointer"
          >
            <Wrench className="w-3.5 h-3.5" style={{ color: "var(--color-accent)" }} />
            <span>Trainer & base weights</span>
            {setupOpen ? (
              <ChevronDown className="w-3.5 h-3.5" style={{ color: "var(--color-muted)" }} />
            ) : (
              <ChevronRight className="w-3.5 h-3.5" style={{ color: "var(--color-muted)" }} />
            )}
          </button>
          <span
            className="text-[11px] font-medium inline-flex items-center gap-1"
            style={{ color: envReady ? "var(--color-ok)" : "var(--color-accent)" }}
          >
            {setupRunning ? (
              <>
                <Loader2 className="w-3 h-3 animate-spin" />
                Working
              </>
            ) : envReady ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5" />
                Ready
              </>
            ) : (
              "Setup needed"
            )}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <div className="rounded-lg px-2.5 py-1.5 flex items-center justify-between" style={{ backgroundColor: "var(--color-paper)" }}>
            <span style={{ color: "var(--color-muted)" }}>ACE-Step 1.5</span>
            <span style={{ color: trainerReady ? "var(--color-ok)" : "var(--color-ink-2)" }}>
              {trainerReady ? "✓ Ready" : "Missing"}
            </span>
          </div>
          <div className="rounded-lg px-2.5 py-1.5 flex items-center justify-between" style={{ backgroundColor: "var(--color-paper)" }}>
            <span style={{ color: "var(--color-muted)" }}>VAE + Text</span>
            <span style={{ color: env?.core_ready ? "var(--color-ok)" : "var(--color-ink-2)" }}>
              {env?.core_ready ? "✓ Ready" : "Missing"}
            </span>
          </div>
        </div>

        {(!envReady || setupOpen) && (
          <div className="flex flex-col gap-2 pt-1.5 border-t kiln-seam">
            {!trainerReady && (
              <button
                type="button"
                disabled={setupRunning || !env}
                onClick={async () => {
                  setError("");
                  setShowSetupLogs(true);
                  try {
                    await trainingApi.runSetup("install_trainer");
                    setEnv(await trainingApi.getEnvironment());
                  } catch (err) {
                    setError((err as Error).message);
                  }
                }}
                className="kiln-btn-ghost w-full text-xs"
                style={{ minHeight: "30px" }}
              >
                <Download className="w-3.5 h-3.5" />
                Install ACE-Step 1.5 trainer (uv venv)
              </button>
            )}

            {(!env?.core_ready || !selectedCkptInstalled) && (
              <button
                type="button"
                disabled={setupRunning || !env}
                onClick={async () => {
                  setError("");
                  setShowSetupLogs(true);
                  try {
                    await trainingApi.runSetup("download_checkpoint", cfg.checkpoint);
                    setEnv(await trainingApi.getEnvironment());
                  } catch (err) {
                    setError((err as Error).message);
                  }
                }}
                className="kiln-btn-ghost w-full text-xs"
                style={{ minHeight: "30px" }}
              >
                <Download className="w-3.5 h-3.5" />
                Download {cfg.checkpoint} + VAE weights
              </button>
            )}

            <p className="text-[11px] leading-snug" style={{ color: "var(--color-muted)" }}>
              audio.cpp GGUF models stay untouched for inference and auto-unload from RTX 5080 VRAM during training.
            </p>
          </div>
        )}

        {(setupRunning || showSetupLogs || env?.setup_task?.error) && (
          <div className="flex flex-col gap-1.5 pt-1.5 border-t kiln-seam">
            <div className="flex items-center justify-between text-[11px]">
              <span className="truncate" style={{ color: env?.setup_task?.error ? "var(--color-err)" : "var(--color-ink-2)" }}>
                {env?.setup_task?.error || env?.setup_task?.step || "Setup output"}
              </span>
              <button
                type="button"
                onClick={() => setShowSetupLogs((s) => !s)}
                aria-expanded={showSetupLogs}
                className="text-[10px] cursor-pointer"
                style={{ color: "var(--color-muted)" }}
              >
                {showSetupLogs ? "Hide" : "Logs"}
              </button>
            </div>
            {showSetupLogs && (env?.setup_task?.log_lines?.length ?? 0) > 0 && (
              <pre
                className="rounded-lg p-2 kiln-mono text-[10px] max-h-32 overflow-y-auto kiln-scroll whitespace-pre-wrap break-all"
                style={{ backgroundColor: "var(--color-paper)", color: "var(--color-ink-2)" }}
              >
                {env?.setup_task.log_lines.slice(-40).join("\n")}
              </pre>
            )}
          </div>
        )}
      </div>

      {/* 2. Dataset Builder */}
      <div className="flex flex-col gap-2.5 pt-3 border-t kiln-seam">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold inline-flex items-center gap-1.5" style={{ color: "var(--color-muted)" }}>
            <Database className="w-3.5 h-3.5" />
            Dataset builder
          </h3>
          <button
            type="button"
            onClick={() => refreshAll()}
            title="Refresh datasets and adapters"
            aria-label="Refresh datasets and adapters"
            className="p-1 rounded hover:bg-white/5 cursor-pointer"
            style={{ color: "var(--color-muted)" }}
          >
            <RefreshCw className="w-3 h-3" />
          </button>
        </div>

        <div className="flex gap-1.5">
          <input
            type="text"
            value={newDsName}
            onChange={(e) => setNewDsName(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleCreateDataset()}
            placeholder="New dataset name..."
            className="kiln-input flex-1 px-2.5 py-1.5 text-xs min-w-0"
          />
          <button
            type="button"
            disabled={creatingDs || !newDsName.trim()}
            onClick={handleCreateDataset}
            className="kiln-btn-ghost px-2.5 text-xs shrink-0"
            style={{ minHeight: "34px" }}
          >
            {creatingDs ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
            New
          </button>
        </div>

        {datasets.length === 0 ? (
          <p className="text-[11px] py-2 text-center" style={{ color: "var(--color-muted)" }}>
            Create a dataset above, then add studio tracks or upload audio.
          </p>
        ) : (
          <div className="flex flex-col gap-1.5">
            {datasets.map((ds) => {
              const selected = ds.name === selectedDsName;
              return (
                <div
                  key={ds.name}
                  className="kiln-well p-2.5 flex items-center gap-2 transition-colors"
                  style={
                    selected
                      ? { boxShadow: "inset 0 0 0 1px var(--color-accent)" }
                      : undefined
                  }
                >
                  <button
                    type="button"
                    onClick={() => setSelectedDsName(ds.name)}
                    aria-pressed={selected}
                    className="flex items-center gap-2 min-w-0 flex-1 text-left cursor-pointer"
                  >
                    <Database className="w-3.5 h-3.5 shrink-0" style={{ color: "var(--color-accent)" }} />
                    <span className="min-w-0 flex-1">
                      <span className="block text-xs font-medium truncate">{ds.name}</span>
                      <span className="block text-[10px]" style={{ color: "var(--color-muted)" }}>
                        {ds.tracks} track{ds.tracks !== 1 ? "s" : ""} ·{" "}
                        {ds.preprocessed_count}/{ds.tracks} .pt cached
                      </span>
                    </span>
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete dataset ${ds.name}`}
                    onClick={async () => {
                      try {
                        await trainingApi.deleteDataset(ds.name);
                        setDatasets((prev) => prev.filter((x) => x.name !== ds.name));
                      } catch (err) {
                        setError((err as Error).message);
                      }
                    }}
                    className="p-1 rounded hover:bg-white/5 cursor-pointer"
                    style={{ color: "var(--color-muted)" }}
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              );
            })}
          </div>
        )}

        {selectedDataset && (
          <div className="kiln-well p-3 flex flex-col gap-2.5">
            <div className="grid grid-cols-2 gap-1.5">
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept="audio/*,.wav,.mp3,.flac,.ogg,.opus,.m4a"
                className="hidden"
                onChange={(e) => handleUploadFiles(e.target.files)}
              />
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="kiln-btn-ghost text-xs"
                style={{ minHeight: "30px" }}
              >
                <Upload className="w-3.5 h-3.5" />
                {uploading ? "Converting..." : "Upload audio"}
              </button>

              <button
                type="button"
                onClick={() => setLibraryPickerOpen((o) => !o)}
                aria-pressed={libraryPickerOpen}
                className="kiln-btn-ghost text-xs"
                style={{ minHeight: "30px" }}
              >
                <Library className="w-3.5 h-3.5" />
                From library
              </button>
            </div>

            {libraryPickerOpen && (
              <div
                className="rounded-lg p-2 flex flex-col gap-2"
                style={{ backgroundColor: "var(--color-paper)" }}
              >
                <div className="flex items-center justify-between text-[11px]">
                  <span style={{ color: "var(--color-muted)" }}>
                    Select tracks ({selectedTrackIds.size})
                  </span>
                  <button
                    type="button"
                    disabled={importingTracks || selectedTrackIds.size === 0}
                    onClick={handleImportLibrary}
                    className="text-[11px] font-semibold cursor-pointer disabled:opacity-40"
                    style={{ color: "var(--color-accent)" }}
                  >
                    {importingTracks ? "Importing..." : "Import selected"}
                  </button>
                </div>

                <div className="max-h-36 overflow-y-auto kiln-scroll flex flex-col gap-1">
                  {recentTracks.length === 0 ? (
                    <span className="text-[11px]" style={{ color: "var(--color-muted)" }}>
                      No library tracks yet.
                    </span>
                  ) : (
                    recentTracks.slice(0, 30).map((t) => {
                      const checked = selectedTrackIds.has(t.id);
                      return (
                        <label
                          key={t.id}
                          className="flex items-center gap-2 text-[11px] px-1.5 py-1 rounded hover:bg-white/5 cursor-pointer"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => {
                              setSelectedTrackIds((prev) => {
                                const next = new Set(prev);
                                if (next.has(t.id)) next.delete(t.id);
                                else next.add(t.id);
                                return next;
                              });
                            }}
                            className="accent-[var(--color-accent)] shrink-0"
                          />
                          <span className="truncate flex-1">{t.title}</span>
                          <span className="kiln-figure text-[10px] shrink-0" style={{ color: "var(--color-muted)" }}>
                            {Math.round(t.duration)}s
                          </span>
                        </label>
                      );
                    })
                  )}
                </div>
              </div>
            )}

            {/* Trigger word & position */}
            <div className="grid grid-cols-3 gap-1.5">
              <input
                key={selectedDataset.name}
                type="text"
                defaultValue={selectedDataset.metadata.custom_tag}
                placeholder="Trigger tag (optional)"
                aria-label="Trigger tag"
                onBlur={async (e) => {
                  const val = e.target.value.trim();
                  if (val !== selectedDataset.metadata.custom_tag) {
                    try {
                      const updated = await trainingApi.patchDataset(selectedDataset.name, {
                        custom_tag: val,
                      });
                      setDatasets((prev) =>
                        prev.map((d) => (d.name === updated.name ? updated : d)),
                      );
                    } catch (err) {
                      setError((err as Error).message);
                    }
                  }
                }}
                className="kiln-input col-span-2 px-2 py-1 text-[11px]"
              />
              <select
                value={selectedDataset.metadata.tag_position}
                aria-label="Trigger tag position"
                onChange={async (e) => {
                  try {
                    const updated = await trainingApi.patchDataset(selectedDataset.name, {
                      tag_position: e.target.value as "prepend" | "append" | "replace",
                    });
                    setDatasets((prev) =>
                      prev.map((d) => (d.name === updated.name ? updated : d)),
                    );
                  } catch (err) {
                    setError((err as Error).message);
                  }
                }}
                className="kiln-input px-1.5 py-1 text-[11px]"
              >
                <option value="prepend">Prepend</option>
                <option value="append">Append</option>
                <option value="replace">Replace</option>
              </select>
            </div>

            {selectedDataset.samples.length > 0 && (
              <div className="flex flex-col gap-1.5 max-h-60 overflow-y-auto kiln-scroll pr-0.5">
                {selectedDataset.samples.map((sample) => (
                  <SampleEditorRow
                    key={sample.filename}
                    sample={sample}
                    onSave={async (patch) => {
                      try {
                        const updated = await trainingApi.patchSample(
                          selectedDataset.name,
                          sample.filename,
                          patch,
                        );
                        setDatasets((prev) =>
                          prev.map((d) => (d.name === updated.name ? updated : d)),
                        );
                      } catch (err) {
                        setError((err as Error).message);
                        throw err;
                      }
                    }}
                    onDelete={async () => {
                      try {
                        const updated = await trainingApi.deleteSample(
                          selectedDataset.name,
                          sample.filename,
                        );
                        setDatasets((prev) =>
                          prev.map((d) => (d.name === updated.name ? updated : d)),
                        );
                      } catch (err) {
                        setError((err as Error).message);
                      }
                    }}
                  />
                ))}
              </div>
            )}

            {selectedDataset.tracks > 0 && (
              <div className="flex items-center justify-between gap-2 pt-1.5 border-t kiln-seam">
                <span className="text-[11px]" style={{ color: "var(--color-muted)" }}>
                  {selectedDataset.preprocessed
                    ? "All .pt tensors cached"
                    : `${selectedDataset.preprocessed_count}/${selectedDataset.tracks} preprocessed`}
                </span>
                <button
                  type="button"
                  disabled={!envReady || hasActiveRun}
                  onClick={async () => {
                    setError("");
                    try {
                      const run = await trainingApi.preprocessDataset(
                        selectedDataset.name,
                        cfg.checkpoint,
                        cfg.max_duration,
                      );
                      setRuns((prev) => [run, ...prev]);
                    } catch (err) {
                      setError((err as Error).message);
                    }
                  }}
                  className="kiln-btn-ghost px-2.5 text-[11px]"
                  style={{ minHeight: "26px" }}
                >
                  Preprocess .pt
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* 3. Training Config */}
      <div className="flex flex-col gap-3 pt-3 border-t kiln-seam">
        <h3 className="text-xs font-semibold inline-flex items-center gap-1.5" style={{ color: "var(--color-muted)" }}>
          <Sliders className="w-3.5 h-3.5" />
          Training configuration
        </h3>

        <div className="grid grid-cols-2 gap-2">
          <div className="col-span-2">
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Adapter name
            </label>
            <input
              type="text"
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              placeholder="my-style-lora"
              className="kiln-input w-full px-2.5 py-1.5 text-xs"
            />
          </div>

          <div className="col-span-2">
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Base checkpoint
            </label>
            <select
              value={cfg.checkpoint}
              onChange={(e) => handleSelectCheckpoint(e.target.value)}
              className="kiln-input w-full px-2.5 py-1.5 text-xs"
            >
              {(env?.variants ?? [
                { id: "acestep-v15-xl-turbo", label: "XL Turbo (4B DiT)", matches_gguf: "xl_turbo_q8dit", installed: false },
                { id: "acestep-v15-xl-sft", label: "XL SFT (4B DiT)", matches_gguf: "xl_sft_q8dit", installed: false },
                { id: "acestep-v15-xl-base", label: "XL Base (4B DiT)", matches_gguf: null, installed: false },
                { id: "acestep-v15-turbo", label: "Turbo (2B DiT)", matches_gguf: "turbo_q8_0", installed: false },
                { id: "acestep-v15-sft", label: "SFT (2B DiT)", matches_gguf: null, installed: false },
                { id: "acestep-v15-base", label: "Base (2B DiT)", matches_gguf: "base_q8_0", installed: false },
              ]).map((v) => (
                <option key={v.id} value={v.id}>
                  {v.label} {v.installed ? "✓" : "(download needed)"}
                </option>
              ))}
            </select>
          </div>

          <div className="col-span-2 flex gap-1.5">
            {(["lora", "lokr"] as const).map((kind) => (
              <button
                key={kind}
                type="button"
                aria-pressed={cfg.adapter_type === kind}
                onClick={() => updateCfg({ adapter_type: kind })}
                className="kiln-btn-ghost flex-1 text-xs uppercase"
                style={{ minHeight: "30px" }}
              >
                {kind === "lora" ? "LoRA (PEFT)" : "LoKR (LyCORIS)"}
              </button>
            ))}
          </div>

          <div>
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Rank
            </label>
            <select
              value={String(cfg.rank)}
              onChange={(e) => updateCfg({ rank: parseInt(e.target.value, 10) })}
              className="kiln-input w-full px-2 py-1.5 text-xs"
            >
              <option value="16">16 (light)</option>
              <option value="32">32</option>
              <option value="64">64 (default)</option>
              <option value="128">128 (high)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Alpha
            </label>
            <input
              type="number"
              min={1}
              value={cfg.alpha}
              onChange={(e) => updateCfg({ alpha: parseInt(e.target.value, 10) || 128 })}
              className="kiln-input w-full px-2.5 py-1.5 text-xs"
            />
          </div>

          <div>
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Epochs
            </label>
            <input
              type="number"
              min={1}
              step={10}
              value={cfg.epochs}
              onChange={(e) => updateCfg({ epochs: parseInt(e.target.value, 10) || 100 })}
              className="kiln-input w-full px-2.5 py-1.5 text-xs"
            />
          </div>

          <div>
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Save every
            </label>
            <input
              type="number"
              min={1}
              value={cfg.save_every}
              onChange={(e) => updateCfg({ save_every: parseInt(e.target.value, 10) || 25 })}
              className="kiln-input w-full px-2.5 py-1.5 text-xs"
            />
          </div>

          <div>
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Learning rate
            </label>
            <select
              value={String(cfg.learning_rate)}
              onChange={(e) => updateCfg({ learning_rate: parseFloat(e.target.value) })}
              className="kiln-input w-full px-2 py-1.5 text-xs"
            >
              <option value="0.0001">1e-4</option>
              <option value="0.00005">5e-5</option>
              <option value="0.00003">3e-5</option>
              <option value="0.00001">1e-5</option>
            </select>
          </div>

          <div>
            <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
              Optimizer
            </label>
            <select
              value={cfg.optimizer_type}
              onChange={(e) =>
                updateCfg({
                  optimizer_type: e.target.value as TrainRunRequest["optimizer_type"],
                })
              }
              className="kiln-input w-full px-2 py-1.5 text-xs"
            >
              <option value="adamw8bit">AdamW 8-bit (16 GB)</option>
              <option value="adamw">AdamW</option>
              <option value="prodigy">Prodigy</option>
              <option value="adafactor">Adafactor</option>
            </select>
          </div>
        </div>

        <details className="kiln-well p-2.5 text-xs">
          <summary className="cursor-pointer font-medium select-none" style={{ color: "var(--color-ink-2)" }}>
            Advanced options & VRAM memory
          </summary>
          <div className="grid grid-cols-2 gap-2 mt-2.5">
            <div>
              <label className="block text-[11px] mb-1" style={{ color: "var(--color-muted)" }}>
                Attention
              </label>
              <select
                value={cfg.attention_type}
                onChange={(e) =>
                  updateCfg({ attention_type: e.target.value as "both" | "self" | "cross" })
                }
                className="kiln-input w-full px-2 py-1 text-xs"
              >
                <option value="both">Self + Cross</option>
                <option value="self">Self only</option>
                <option value="cross">Cross only</option>
              </select>
            </div>

            <div>
              <label className="block text-[11px] mb-1" style={{ color: "var(--color-muted)" }}>
                Grad accum
              </label>
              <input
                type="number"
                min={1}
                value={cfg.gradient_accumulation}
                onChange={(e) =>
                  updateCfg({ gradient_accumulation: parseInt(e.target.value, 10) || 4 })
                }
                className="kiln-input w-full px-2 py-1 text-xs"
              />
            </div>

            <div>
              <label className="block text-[11px] mb-1" style={{ color: "var(--color-muted)" }}>
                CFG dropout
              </label>
              <input
                type="number"
                step={0.05}
                min={0}
                max={1}
                value={cfg.cfg_ratio}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  updateCfg({ cfg_ratio: Number.isNaN(v) ? 0.15 : v });
                }}
                className="kiln-input w-full px-2 py-1 text-xs"
              />
            </div>

            <div>
              <label className="block text-[11px] mb-1" style={{ color: "var(--color-muted)" }}>
                Seed
              </label>
              <input
                type="number"
                value={cfg.seed}
                onChange={(e) => {
                  const v = parseInt(e.target.value, 10);
                  updateCfg({ seed: Number.isNaN(v) ? 42 : v });
                }}
                className="kiln-input w-full px-2 py-1 text-xs"
              />
            </div>

            <label className="col-span-2 flex items-center gap-2 text-[11px] pt-1 cursor-pointer">
              <input
                type="checkbox"
                checked={cfg.gradient_checkpointing}
                onChange={(e) => updateCfg({ gradient_checkpointing: e.target.checked })}
                className="accent-[var(--color-accent)]"
              />
              Gradient checkpointing (saves ~50% VRAM)
            </label>

            <label className="col-span-2 flex items-center gap-2 text-[11px] cursor-pointer">
              <input
                type="checkbox"
                checked={cfg.offload_encoder}
                onChange={(e) => updateCfg({ offload_encoder: e.target.checked })}
                className="accent-[var(--color-accent)]"
              />
              Offload encoder/VAE to CPU (recommended on 16 GB)
            </label>

            <label className="col-span-2 flex items-center gap-2 text-[11px] cursor-pointer">
              <input
                type="checkbox"
                checked={cfg.force_preprocess}
                onChange={(e) => updateCfg({ force_preprocess: e.target.checked })}
                className="accent-[var(--color-accent)]"
              />
              Re-preprocess cached .pt tensors
            </label>
          </div>
        </details>

        <button
          type="button"
          disabled={!canStart}
          onClick={handleStartRun}
          className="kiln-btn-ember w-full"
        >
          {launching || hasActiveRun ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              {hasActiveRun ? "Training in progress..." : "Starting..."}
            </>
          ) : (
            <>
              <Play className="w-4 h-4" />
              {selectedDataset?.preprocessed ? "Start Training" : "Preprocess & Start Training"}
            </>
          )}
        </button>

        {!canStart && !hasActiveRun && (
          <p className="text-[11px] text-center" style={{ color: "var(--color-muted)" }}>
            {!envReady
              ? "Complete Trainer & Base Weights setup above first."
              : !selectedDataset || selectedDataset.tracks === 0
                ? "Select a dataset with at least 1 track."
                : ""}
          </p>
        )}
      </div>

      {/* 4. Runs */}
      {runs.length > 0 && (
        <div className="flex flex-col gap-2.5 pt-3 border-t kiln-seam">
          <h3 className="text-xs font-semibold" style={{ color: "var(--color-muted)" }}>
            Training runs ({runs.length})
          </h3>
          {runs.map((run) => (
            <RunCard
              key={run.id}
              run={run}
              activeLoraPath={activeLoraPath}
              onStop={async () => {
                try {
                  const updated = await trainingApi.stopRun(run.id);
                  setRuns((prev) => prev.map((r) => (r.id === run.id ? updated : r)));
                } catch (err) {
                  setError((err as Error).message);
                }
              }}
              onDelete={async () => {
                try {
                  await trainingApi.deleteRun(run.id);
                  setRuns((prev) => prev.filter((r) => r.id !== run.id));
                } catch (err) {
                  setError((err as Error).message);
                }
              }}
              onUseAdapter={onUseAdapter}
            />
          ))}
        </div>
      )}

      {/* 5. Saved Adapters */}
      {adapters.length > 0 && (
        <div className="flex flex-col gap-2 pt-3 border-t kiln-seam">
          <h3 className="text-xs font-semibold" style={{ color: "var(--color-muted)" }}>
            Trained adapters ({adapters.length})
          </h3>
          {adapters.map((ad) => {
            const applied = activeLoraPath === ad.path;
            const deleting = deletingAdapter === ad.name;
            return (
              <div key={ad.path} className="kiln-well p-2.5 flex items-center gap-2">
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-medium truncate">{ad.name}</div>
                  <div className="kiln-figure text-[10px]" style={{ color: "var(--color-muted)" }}>
                    {ad.kind.toUpperCase()}
                    {ad.rank ? ` · r=${ad.rank}` : ""}
                    {ad.alpha ? `/${ad.alpha}` : ""} · {ad.size_mb} MB
                  </div>
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    setDeletingAdapter(ad.name);
                    setError("");
                    try {
                      await trainingApi.deleteAdapter(ad.name);
                      setAdapters((prev) => prev.filter((a) => a.path !== ad.path));
                    } catch (err) {
                      setError((err as Error).message);
                    } finally {
                      setDeletingAdapter(null);
                    }
                  }}
                  disabled={applied || deleting}
                  title={
                    applied
                      ? "Adapter is active in Parameters"
                      : deleting
                        ? "Deleting adapter..."
                        : "Delete adapter"
                  }
                  aria-label={`Delete adapter ${ad.name}`}
                  className="p-1 rounded hover:bg-white/5 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                  style={{ color: "var(--color-muted)" }}
                >
                  {deleting ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Trash2 className="w-3 h-3" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => onUseAdapter(ad.path)}
                  className={applied ? "kiln-btn-ghost px-2.5 text-xs shrink-0" : "kiln-btn-ember px-2.5 text-xs shrink-0"}
                  style={{ minHeight: "28px" }}
                >
                  <Zap className="w-3 h-3" />
                  {applied ? "Active" : "Use"}
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
