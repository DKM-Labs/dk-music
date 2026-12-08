import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Download,
  HardDrive,
  Info,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { trainingApi } from "../api/trainingClient";
import { TrainingPanel } from "./TrainingPanel";
import type { TrainAdapter } from "../types/training";
import {
  ACE_ROUTE_DESCRIPTIONS,
  ACE_VARIANT_DESCRIPTIONS,
  YUE2_COT_DESCRIPTIONS,
  analyzeComposerParams,
} from "../lib/paramGuide";
import type { InspectorTab } from "../lib/storage";
import type {
  AceRoute,
  ComposerState,
  EngineModel,
  GpuInfo,
  ModelCatalogItem,
  SystemStatus,
  Track,
} from "../types/studio";

interface InspectorDrawerProps {
  open: boolean;
  onCloseMobile: () => void;
  tab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  composer: ComposerState;
  onComposerChange: (patch: Partial<ComposerState>) => void;
  status: SystemStatus | null;
  activeTrack: Track | null;
  recentTracks: Track[];
  logs: string[];
  catalog: ModelCatalogItem[];
  gpu: GpuInfo | null;
  onInstallModel: (packageId: string) => Promise<void>;
  onUnloadModels: () => Promise<void>;
  onResetSaved: () => void;
}

export function InspectorDrawer({
  open,
  onCloseMobile,
  tab,
  onTabChange,
  composer,
  onComposerChange,
  status,
  activeTrack,
  recentTracks,
  logs,
  catalog,
  gpu,
  onInstallModel,
  onUnloadModels,
  onResetSaved,
}: InspectorDrawerProps) {
  const [uploadingField, setUploadingField] = useState<"reference_audio" | "source_audio" | null>(
    null,
  );
  const [uploadErr, setUploadErr] = useState("");
  const [installingId, setInstallingId] = useState<string | null>(null);
  const [unloading, setUnloading] = useState(false);
  const [modelMsg, setModelMsg] = useState("");
  const [savedAdapters, setSavedAdapters] = useState<TrainAdapter[]>([]);

  const analysis = useMemo(() => analyzeComposerParams(composer), [composer]);

  useEffect(() => {
    if (!open || tab !== "params") return;
    let cancelled = false;
    trainingApi
      .listAdapters()
      .then((adapters) => {
        if (!cancelled) setSavedAdapters(adapters);
      })
      .catch(() => {
        // Adapter list is optional; keep any previously loaded entries.
      });
    return () => {
      cancelled = true;
    };
  }, [open, tab]);

  if (!open) return null;

  const isAce = composer.engine_model === "ace_step";
  const installedAce = status?.installed_packages?.ace_step ?? {};
  const installedYue = status?.installed_packages?.yue2 ?? {};
  const needsSource = isAce && composer.ace_route !== "text2music";

  const handleUpload = async (file: File | undefined, field: "reference_audio" | "source_audio") => {
    if (!file) return;
    setUploadingField(field);
    setUploadErr("");
    try {
      const res = await api.uploadAudio(file);
      onComposerChange({ [field]: res.path });
    } catch (err) {
      setUploadErr((err as Error).message);
    } finally {
      setUploadingField(null);
    }
  };

  return (
    <>
      <div
        className="fixed inset-0 z-30 lg:hidden"
        style={{ backgroundColor: "rgba(0, 0, 0, 0.6)" }}
        onClick={onCloseMobile}
      />

      <aside
        aria-label="Studio controls"
        className="fixed top-14 bottom-9 left-0 z-40 w-[340px] lg:static lg:inset-auto lg:w-[340px] shrink-0 border-r kiln-seam flex flex-col min-h-0"
        style={{ backgroundColor: "var(--color-paper)" }}
      >
        {/* Drawer Tabs */}
        <div className="p-3 border-b kiln-seam flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1">
            {(
              [
                ["params", "Parameters"],
                ["telemetry", "Telemetry"],
                ["models", "Models"],
                ["training", "Training"],
              ] as [InspectorTab, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                aria-pressed={tab === id}
                onClick={() => onTabChange(id)}
                className="kiln-btn-ghost px-2.5 text-xs"
                style={{ minHeight: "30px" }}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onCloseMobile}
            className="kiln-btn-ghost px-2 lg:hidden"
            aria-label="Close controls"
            style={{ minHeight: "28px" }}
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Drawer Content */}
        <div className="flex-1 overflow-y-auto kiln-scroll p-4 flex flex-col gap-5 min-h-0">
          {tab === "params" && (
            <>
              {/* Live Result Impact Preview */}
              <div className="kiln-well p-3 flex flex-col gap-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
                    <Sparkles className="w-3.5 h-3.5 shrink-0" style={{ color: "var(--color-accent)" }} />
                    Expected result
                  </span>
                  <span className="kiln-figure text-[11px]" style={{ color: "var(--color-ink-2)" }}>
                    {analysis.headline}
                  </span>
                </div>

                <ul className="flex flex-col gap-1.5">
                  {analysis.effects.map((item) => (
                    <li key={item.label} className="text-[11px] leading-snug">
                      <span
                        className="font-medium mr-1"
                        style={{
                          color:
                            item.tone === "warn"
                              ? "var(--color-err)"
                              : item.tone === "accent"
                                ? "var(--color-accent)"
                                : "var(--color-ink-2)",
                        }}
                      >
                        {item.label}:
                      </span>
                      <span style={{ color: "var(--color-muted)" }}>{item.detail}</span>
                    </li>
                  ))}
                </ul>

                {analysis.warnings.length > 0 && (
                  <div
                    className="pt-1.5 border-t kiln-seam flex flex-col gap-1 text-[11px]"
                    style={{ color: "var(--color-accent)" }}
                  >
                    {analysis.warnings.map((w, idx) => (
                      <div key={idx} className="flex items-start gap-1.5 leading-snug">
                        <Info className="w-3 h-3 shrink-0 mt-0.5" />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex flex-col gap-3">
                <div>
                  <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                    Generation engine
                  </label>
                  <select
                    value={composer.engine_model}
                    onChange={(e) =>
                      onComposerChange({ engine_model: e.target.value as EngineModel })
                    }
                    className="kiln-input w-full px-2.5 py-1.5 text-xs"
                  >
                    <option value="ace_step">ACE-Step 1.5 XL</option>
                    <option value="yue2">YuE2-3B</option>
                  </select>
                  <p className="text-[11px] mt-1 leading-snug" style={{ color: "var(--color-muted)" }}>
                    {isAce
                      ? "48 kHz stereo diffusion + stem/cover/repaint editing across 50+ languages."
                      : "Symbolic ABC score planner + AR/NAR music synthesis with Oobleck VAE."}
                  </p>
                </div>
              </div>

              {isAce ? (
                <div className="flex flex-col gap-3">
                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Checkpoint
                    </label>
                    <select
                      value={composer.ace_variant}
                      onChange={(e) => onComposerChange({ ace_variant: e.target.value })}
                      className="kiln-input w-full px-2.5 py-1.5 text-xs"
                    >
                      {(
                        [
                          ["xl_turbo_q8dit", "XL Turbo Q8DiT (10.7 GB)"],
                          ["xl_sft_q8dit", "XL SFT Q8DiT (10.7 GB)"],
                          ["turbo_bf16", "1.5 Turbo BF16 (10.1 GB)"],
                          ["turbo_q8_0", "1.5 Turbo Q8_0 (6.7 GB)"],
                          ["base_q8_0", "1.5 Base Q8_0 (6.7 GB)"],
                        ] as const
                      ).map(([val, label]) => (
                        <option key={val} value={val}>
                          {label} {installedAce[val] ? "✓" : "(auto-install)"}
                        </option>
                      ))}
                    </select>
                    <p className="text-[11px] mt-1 leading-snug" style={{ color: "var(--color-muted)" }}>
                      {ACE_VARIANT_DESCRIPTIONS[composer.ace_variant] ??
                        "Select an ACE-Step checkpoint."}
                    </p>
                  </div>

                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Mode
                      </label>
                      <select
                        value={composer.ace_route}
                        onChange={(e) =>
                          onComposerChange({ ace_route: e.target.value as AceRoute })
                        }
                        className="kiln-input w-full px-2 py-1.5 text-xs"
                      >
                        <option value="text2music">Generate</option>
                        <option value="cover">Cover</option>
                        <option value="cover-nofsq">Direct cover</option>
                        <option value="repaint">Repaint section</option>
                        <option value="complete">Continue</option>
                        <option value="lego">Add track</option>
                        <option value="extract">Extract stem</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Duration
                      </label>
                      <select
                        value={String(composer.duration_sec)}
                        onChange={(e) =>
                          onComposerChange({ duration_sec: parseFloat(e.target.value) })
                        }
                        className="kiln-input w-full px-2 py-1.5 text-xs"
                      >
                        <option value="-1">Auto</option>
                        <option value="15">15 s</option>
                        <option value="30">30 s</option>
                        <option value="60">60 s</option>
                        <option value="120">120 s</option>
                        <option value="180">180 s</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Language
                      </label>
                      <select
                        value={composer.language}
                        onChange={(e) => onComposerChange({ language: e.target.value })}
                        className="kiln-input w-full px-2 py-1.5 text-xs"
                      >
                        <option value="en">English (en)</option>
                        <option value="pt">Portuguese (pt)</option>
                        <option value="es">Spanish (es)</option>
                        <option value="fr">French (fr)</option>
                        <option value="de">German (de)</option>
                        <option value="ja">Japanese (ja)</option>
                        <option value="ko">Korean (ko)</option>
                        <option value="zh">Chinese (zh)</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Sampler
                      </label>
                      <select
                        value={composer.sampler_mode}
                        onChange={(e) =>
                          onComposerChange({ sampler_mode: e.target.value as "euler" | "heun" })
                        }
                        className="kiln-input w-full px-2 py-1.5 text-xs"
                      >
                        <option value="euler">Euler</option>
                        <option value="heun">Heun</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        BPM
                      </label>
                      <input
                        type="number"
                        min={0}
                        max={300}
                        value={composer.bpm ?? ""}
                        onChange={(e) =>
                          onComposerChange({
                            bpm: e.target.value ? parseInt(e.target.value, 10) : null,
                          })
                        }
                        placeholder="Auto"
                        className="kiln-input w-full px-2.5 py-1.5 text-xs"
                      />
                    </div>

                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Key / Scale
                      </label>
                      <input
                        type="text"
                        value={composer.keyscale}
                        onChange={(e) => onComposerChange({ keyscale: e.target.value })}
                        placeholder="C major"
                        className="kiln-input w-full px-2.5 py-1.5 text-xs"
                      />
                    </div>
                  </div>

                  <p className="text-[11px] leading-snug" style={{ color: "var(--color-muted)" }}>
                    {ACE_ROUTE_DESCRIPTIONS[composer.ace_route]}
                  </p>

                  <div className="grid grid-cols-2 gap-2.5 items-center">
                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Time signature
                      </label>
                      <input
                        type="text"
                        value={composer.timesignature}
                        onChange={(e) => onComposerChange({ timesignature: e.target.value })}
                        placeholder="4/4"
                        className="kiln-input w-full px-2.5 py-1.5 text-xs"
                      />
                    </div>

                    <label
                      className="inline-flex items-center gap-2 text-xs pt-4 cursor-pointer"
                      title="Runs the 1.7B planner to infer structure, tempo, and semantic codes before diffusion"
                    >
                      <input
                        type="checkbox"
                        checked={composer.enable_thinking}
                        onChange={(e) => onComposerChange({ enable_thinking: e.target.checked })}
                        className="kiln-range w-4 h-4"
                      />
                      Planner thinking
                    </label>
                  </div>

                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Negative prompt
                    </label>
                    <input
                      type="text"
                      value={composer.negative_prompt}
                      onChange={(e) => onComposerChange({ negative_prompt: e.target.value })}
                      placeholder="Optional exclusions"
                      className="kiln-input w-full px-2.5 py-1.5 text-xs"
                    />
                  </div>

                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Timbre reference (MP3, WAV, FLAC, M4A…)
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={composer.reference_audio}
                        onChange={(e) => onComposerChange({ reference_audio: e.target.value })}
                        placeholder="Path or upload"
                        className="kiln-input flex-1 px-2.5 py-1.5 text-xs min-w-0"
                      />
                      <label className="kiln-btn-ghost px-2.5 cursor-pointer shrink-0">
                        <Upload className="w-3.5 h-3.5" />
                        {uploadingField === "reference_audio" ? "..." : "File"}
                        <input
                          type="file"
                          accept="audio/*,.mp3,.wav,.flac,.ogg,.opus,.m4a,.aac,.wma,.webm,.mp4"
                          className="hidden"
                          onChange={(e) => handleUpload(e.target.files?.[0], "reference_audio")}
                        />
                      </label>
                    </div>
                  </div>

                  {needsSource && (
                    <div className="pt-2 border-t kiln-seam flex flex-col gap-2.5">
                      <div>
                        <div className="flex items-center justify-between mb-1">
                          <label className="text-xs" style={{ color: "var(--color-muted)" }}>
                            Source audio
                          </label>
                          {activeTrack && (
                            <button
                              type="button"
                              onClick={() =>
                                onComposerChange({ source_audio: `outputs/${activeTrack.filename}` })
                              }
                              className="text-[11px] underline"
                            >
                              Use active track
                            </button>
                          )}
                        </div>
                        <div className="flex gap-1.5">
                          <input
                            type="text"
                            value={composer.source_audio}
                            onChange={(e) => onComposerChange({ source_audio: e.target.value })}
                            placeholder="Upload or pick track"
                            className="kiln-input flex-1 px-2.5 py-1.5 text-xs min-w-0"
                          />
                          <label className="kiln-btn-ghost px-2.5 cursor-pointer shrink-0">
                            <Upload className="w-3.5 h-3.5" />
                            {uploadingField === "source_audio" ? "..." : "File"}
                            <input
                              type="file"
                              accept="audio/*,.mp3,.wav,.flac,.ogg,.opus,.m4a,.aac,.wma,.webm,.mp4"
                              className="hidden"
                              onChange={(e) => handleUpload(e.target.files?.[0], "source_audio")}
                            />
                          </label>
                        </div>
                        {recentTracks.length > 0 && (
                          <select
                            value=""
                            onChange={(e) => {
                              if (e.target.value) onComposerChange({ source_audio: e.target.value });
                            }}
                            className="kiln-input w-full px-2 py-1 text-[11px] mt-1.5"
                          >
                            <option value="">Pick recent track…</option>
                            {recentTracks.slice(0, 12).map((t) => (
                              <option key={t.id} value={`outputs/${t.filename}`}>
                                {t.title} ({t.duration}s)
                              </option>
                            ))}
                          </select>
                        )}
                      </div>

                      {(composer.ace_route === "cover" || composer.ace_route === "cover-nofsq") && (
                        <div>
                          <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                            Cover strength: {composer.audio_cover_strength}
                          </label>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={composer.audio_cover_strength}
                            onChange={(e) =>
                              onComposerChange({ audio_cover_strength: parseFloat(e.target.value) })
                            }
                            className="kiln-range w-full"
                          />
                        </div>
                      )}

                      {(composer.ace_route === "lego" || composer.ace_route === "extract") && (
                        <div>
                          <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                            Target stem (vocals, guitar, drums…)
                          </label>
                          <input
                            type="text"
                            value={composer.track_name}
                            onChange={(e) => onComposerChange({ track_name: e.target.value })}
                            placeholder="vocals"
                            className="kiln-input w-full px-2.5 py-1.5 text-xs"
                          />
                        </div>
                      )}

                      {composer.ace_route === "repaint" && (
                        <div className="grid grid-cols-3 gap-2">
                          <div>
                            <label className="block text-[11px] mb-1" style={{ color: "var(--color-muted)" }}>
                              Start (s)
                            </label>
                            <input
                              type="number"
                              step={0.5}
                              value={composer.repainting_start}
                              onChange={(e) =>
                                onComposerChange({
                                  repainting_start: parseFloat(e.target.value) || 0,
                                })
                              }
                              className="kiln-input w-full px-2 py-1 text-xs"
                            />
                          </div>
                          <div>
                            <label className="block text-[11px] mb-1" style={{ color: "var(--color-muted)" }}>
                              End (s)
                            </label>
                            <input
                              type="number"
                              step={0.5}
                              value={composer.repainting_end}
                              onChange={(e) =>
                                onComposerChange({
                                  repainting_end: parseFloat(e.target.value) || 10,
                                })
                              }
                              className="kiln-input w-full px-2 py-1 text-xs"
                            />
                          </div>
                          <div>
                            <label className="block text-[11px] mb-1" style={{ color: "var(--color-muted)" }}>
                              Strength
                            </label>
                            <input
                              type="number"
                              step={0.1}
                              min={0}
                              max={1}
                              value={composer.repaint_strength}
                              onChange={(e) =>
                                onComposerChange({
                                  repaint_strength: parseFloat(e.target.value) || 0.5,
                                })
                              }
                              className="kiln-input w-full px-2 py-1 text-xs"
                            />
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {uploadErr && (
                    <p className="text-xs" style={{ color: "var(--color-err)" }}>
                      {uploadErr}
                    </p>
                  )}

                  <div>
                    <div className="flex items-center justify-between mb-1">
                      <label className="text-xs" style={{ color: "var(--color-muted)" }}>
                        Adapter (LoRA / LoKr)
                      </label>
                      <button
                        type="button"
                        onClick={() => onTabChange("training")}
                        className="text-[11px] hover:underline cursor-pointer"
                        style={{ color: "var(--color-accent)" }}
                      >
                        Train new
                      </button>
                    </div>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={composer.ace_lora}
                        onChange={(e) => onComposerChange({ ace_lora: e.target.value })}
                        placeholder="Path to adapter"
                        aria-label="Adapter path"
                        className="kiln-input flex-1 px-2.5 py-1.5 text-xs min-w-0"
                      />
                      {composer.ace_lora && (
                        <button
                          type="button"
                          onClick={() => onComposerChange({ ace_lora: "" })}
                          title="Clear adapter"
                          aria-label="Clear adapter"
                          className="kiln-btn-ghost px-2 shrink-0"
                          style={{ minHeight: "34px" }}
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      )}
                      <input
                        type="number"
                        step={0.1}
                        value={composer.ace_lora_scale}
                        onChange={(e) =>
                          onComposerChange({ ace_lora_scale: parseFloat(e.target.value) || 1.0 })
                        }
                        aria-label="Adapter scale"
                        className="kiln-input w-16 px-2 py-1.5 text-xs"
                      />
                    </div>
                    {savedAdapters.length > 0 && (
                      <select
                        value={savedAdapters.some((a) => a.path === composer.ace_lora) ? composer.ace_lora : ""}
                        onChange={(e) => {
                          if (e.target.value) {
                            onComposerChange({ ace_lora: e.target.value });
                          }
                        }}
                        aria-label="Choose trained adapter"
                        className="kiln-input w-full mt-1.5 px-2.5 py-1.5 text-xs"
                      >
                        <option value="">Choose trained adapter...</option>
                        {savedAdapters.map((ad) => (
                          <option key={ad.path} value={ad.path}>
                            {ad.name} ({ad.kind.toUpperCase()}
                            {ad.rank ? ` r=${ad.rank}` : ""})
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                </div>
              ) : (
                <div className="flex flex-col gap-3">
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Precision
                      </label>
                      <select
                        value={composer.quantization}
                        onChange={(e) =>
                          onComposerChange({
                            quantization: e.target.value as "q8_0" | "q4_0" | "bf16",
                          })
                        }
                        className="kiln-input w-full px-2 py-1.5 text-xs"
                      >
                        <option value="q8_0">Q8_0 {installedYue.q8_0 ? "✓" : "(auto)"}</option>
                        <option value="q4_0">Q4_0 {installedYue.q4_0 ? "✓" : "(auto)"}</option>
                        <option value="bf16">BF16 {installedYue.bf16 ? "✓" : "(auto)"}</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                        Score planning
                      </label>
                      <select
                        value={composer.cot}
                        onChange={(e) =>
                          onComposerChange({ cot: e.target.value as "off" | "melody" | "full" })
                        }
                        className="kiln-input w-full px-2 py-1.5 text-xs"
                      >
                        <option value="off">Off</option>
                        <option value="melody">Melody</option>
                        <option value="full">Full</option>
                      </select>
                    </div>
                  </div>
                  <p className="text-[11px] leading-snug" style={{ color: "var(--color-muted)" }}>
                    {YUE2_COT_DESCRIPTIONS[composer.cot]}
                  </p>

                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Max length
                    </label>
                    <select
                      value={String(composer.semantic_max_tokens)}
                      onChange={(e) =>
                        onComposerChange({ semantic_max_tokens: parseInt(e.target.value, 10) })
                      }
                      className="kiln-input w-full px-2.5 py-1.5 text-xs"
                    >
                      <option value="0">Auto (up to 9000 tokens)</option>
                      <option value="750">Short (~30 s, 750 tokens)</option>
                      <option value="1500">Medium (~60 s, 1500 tokens)</option>
                      <option value="3000">Long (~120 s, 3000 tokens)</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Custom ABC score
                    </label>
                    <textarea
                      rows={3}
                      value={composer.abc_override}
                      onChange={(e) => onComposerChange({ abc_override: e.target.value })}
                      placeholder="Optional ABC notation"
                      className="kiln-input kiln-mono w-full p-2 text-xs"
                    />
                  </div>

                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Planner adapter
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={composer.ar_lora}
                        onChange={(e) => onComposerChange({ ar_lora: e.target.value })}
                        placeholder="Path to adapter"
                        className="kiln-input flex-1 px-2.5 py-1.5 text-xs min-w-0"
                      />
                      <input
                        type="number"
                        step={0.1}
                        value={composer.ar_lora_scale}
                        onChange={(e) =>
                          onComposerChange({ ar_lora_scale: parseFloat(e.target.value) || 1.0 })
                        }
                        className="kiln-input w-16 px-2 py-1.5 text-xs"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Acoustic adapter
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={composer.nar_lora}
                        onChange={(e) => onComposerChange({ nar_lora: e.target.value })}
                        placeholder="Path to adapter"
                        className="kiln-input flex-1 px-2.5 py-1.5 text-xs min-w-0"
                      />
                      <input
                        type="number"
                        step={0.1}
                        value={composer.nar_lora_scale}
                        onChange={(e) =>
                          onComposerChange({ nar_lora_scale: parseFloat(e.target.value) || 1.0 })
                        }
                        className="kiln-input w-16 px-2 py-1.5 text-xs"
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Shared Sampling */}
              <div className="pt-4 border-t kiln-seam flex flex-col gap-3">
                <h3 className="text-xs font-semibold" style={{ color: "var(--color-muted)" }}>
                  Sampling & memory
                </h3>

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Performance mode
                    </label>
                    <select
                      value={composer.perf_mode}
                      onChange={(e) =>
                        onComposerChange({ perf_mode: e.target.value as "cuda_perf" | "off" })
                      }
                      className="kiln-input w-full px-2 py-1.5 text-xs"
                    >
                      <option value="cuda_perf">Fast (GPU packed)</option>
                      <option value="off">Standard</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-xs mb-1" style={{ color: "var(--color-muted)" }}>
                      Seed
                    </label>
                    <input
                      type="number"
                      min={0}
                      value={composer.seed}
                      onChange={(e) =>
                        onComposerChange({ seed: parseInt(e.target.value || "42", 10) })
                      }
                      className="kiln-input w-full px-2.5 py-1.5 text-xs"
                    />
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span style={{ color: "var(--color-muted)" }}>Steps</span>
                    <span className="kiln-figure">{composer.steps}</span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={50}
                    step={1}
                    value={composer.steps}
                    onChange={(e) => onComposerChange({ steps: parseInt(e.target.value, 10) })}
                    className="kiln-range w-full"
                  />
                  <p className="text-[11px] mt-1 leading-snug" style={{ color: "var(--color-muted)" }}>
                    {isAce
                      ? "More denoising steps refine detail; Turbo caps at 8, SFT/Base benefit from 15–40."
                      : "NAR midpoint ODE steps (8 recommended; fewer is faster but noisier)."}
                  </p>
                </div>

                <div>
                  <div className="flex items-center justify-between gap-2 text-xs mb-1">
                    <span style={{ color: "var(--color-muted)" }}>Guidance (CFG)</span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        aria-pressed={composer.auto_guidance}
                        onClick={() =>
                          onComposerChange({
                            auto_guidance: !composer.auto_guidance,
                            ...(composer.auto_guidance
                              ? { guidance: analysis.autoGuidance.value }
                              : {}),
                          })
                        }
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: "22px" }}
                        title="Automatically pick the optimal guidance scale for the active engine, checkpoint, and mode"
                      >
                        Auto
                      </button>
                      <span className="kiln-figure">
                        {analysis.effectiveGuidance}
                        {composer.auto_guidance ? " (auto)" : ""}
                      </span>
                    </div>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={10}
                    step={0.05}
                    value={analysis.effectiveGuidance}
                    onChange={(e) =>
                      onComposerChange({
                        auto_guidance: false,
                        guidance: parseFloat(e.target.value),
                      })
                    }
                    className="kiln-range w-full"
                  />
                  <p className="text-[11px] mt-1 leading-snug" style={{ color: "var(--color-muted)" }}>
                    {composer.auto_guidance
                      ? analysis.autoGuidance.reason
                      : "Manual CFG scale — drag slider or toggle Auto to reset."}
                  </p>
                </div>

                <label
                  className="inline-flex items-center gap-2 text-xs cursor-pointer"
                  title="Frees intermediate phase graphs between encoder, diffusion, and VAE decode (prevents 16 GB VRAM paging slowdowns)"
                >
                  <input
                    type="checkbox"
                    checked={composer.mem_saver}
                    onChange={(e) => onComposerChange({ mem_saver: e.target.checked })}
                    className="kiln-range w-4 h-4"
                  />
                  Free phase buffers (recommended on 16 GB VRAM)
                </label>

                <button
                  type="button"
                  onClick={onResetSaved}
                  className="kiln-btn-ghost text-xs self-start"
                  style={{ color: "var(--color-muted)" }}
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Reset saved settings
                </button>
              </div>
            </>
          )}

          {tab === "telemetry" && (
            <div className="flex flex-col gap-4">
              <div className="flex flex-col gap-1.5">
                <h3 className="text-xs font-semibold" style={{ color: "var(--color-muted)" }}>
                  Score & metadata
                </h3>
                <textarea
                  readOnly
                  rows={7}
                  value={activeTrack?.abc_or_info ?? ""}
                  placeholder="Generated score or track metadata appears here"
                  className="kiln-input kiln-mono w-full p-2.5 text-[11px]"
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <h3 className="text-xs font-semibold" style={{ color: "var(--color-muted)" }}>
                  Engine logs ({logs.length})
                </h3>
                <pre
                  className="kiln-well kiln-mono p-3 text-[11px] max-h-80 overflow-y-auto kiln-scroll whitespace-pre-wrap break-all"
                  style={{ color: "var(--color-ink-2)" }}
                >
                  {logs.length > 0 ? logs.slice(-80).join("\n") : "No logs yet."}
                </pre>
              </div>
            </div>
          )}

          {tab === "models" && (
            <div className="flex flex-col gap-4">
              <div className="kiln-well p-3 flex flex-col gap-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <HardDrive className="w-4 h-4 shrink-0" style={{ color: "var(--color-ink-2)" }} />
                    <span className="text-xs font-medium truncate">
                      {gpu?.name ?? "RTX 5080"} · {gpu?.vram_total_mb ?? 16275} MiB
                    </span>
                  </div>
                  <button
                    type="button"
                    disabled={unloading}
                    onClick={async () => {
                      setUnloading(true);
                      try {
                        await onUnloadModels();
                        setModelMsg("Unloaded resident models from GPU VRAM.");
                      } finally {
                        setUnloading(false);
                      }
                    }}
                    className="kiln-btn-ghost px-2.5 text-xs shrink-0"
                    style={{ minHeight: "28px" }}
                  >
                    <Trash2 className="w-3 h-3" />
                    {unloading ? "..." : "Unload"}
                  </button>
                </div>
                {modelMsg && (
                  <p className="text-[11px]" style={{ color: "var(--color-muted)" }}>
                    {modelMsg}
                  </p>
                )}
              </div>

              <div className="flex flex-col gap-2">
                {catalog.map((item) => {
                  const busy = installingId === item.package_id;
                  return (
                    <div key={item.package_id} className="kiln-well p-3 flex flex-col gap-2">
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="text-xs font-medium">{item.display_name}</div>
                          <p className="text-[11px] mt-0.5" style={{ color: "var(--color-muted)" }}>
                            {item.description}
                          </p>
                        </div>
                        <span className="kiln-figure text-xs shrink-0" style={{ color: "var(--color-ink-2)" }}>
                          {item.size_gb} GB
                        </span>
                      </div>

                      <div className="flex items-center justify-between pt-1.5 border-t kiln-seam">
                        <span className="kiln-mono text-[10px]" style={{ color: "var(--color-muted)" }}>
                          {item.package_id}
                        </span>
                        {item.installed ? (
                          <span
                            className="text-xs font-medium inline-flex items-center gap-1"
                            style={{ color: "var(--color-ok)" }}
                          >
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            Installed
                          </span>
                        ) : (
                          <button
                            type="button"
                            disabled={installingId !== null}
                            onClick={async () => {
                              setInstallingId(item.package_id);
                              setModelMsg(`Installing ${item.package_id}…`);
                              try {
                                await onInstallModel(item.package_id);
                                setModelMsg(`Installed ${item.package_id}.`);
                              } catch (err) {
                                setModelMsg(`Install failed: ${(err as Error).message}`);
                              } finally {
                                setInstallingId(null);
                              }
                            }}
                            className="kiln-btn-ghost px-2.5 text-xs"
                            style={{ minHeight: "28px" }}
                          >
                            <Download className="w-3 h-3" />
                            {busy ? "Installing..." : "Install"}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {tab === "training" && (
            <TrainingPanel
              recentTracks={recentTracks}
              activeLoraPath={composer.ace_lora}
              onUseAdapter={(path) => {
                onComposerChange({ ace_lora: path, engine_model: "ace_step" });
                onTabChange("params");
              }}
            />
          )}
        </div>
      </aside>
    </>
  );
}
