import type { ComposerState } from "../types/studio";

const STORAGE_KEY = "dk_music_studio_v5";
const LEGACY_KEYS = [
  "dk_music_studio_v4",
  "dk_music_studio_v3",
  "yue2_studio_settings_v2",
  "yue2_studio_settings_v1",
];

export type InspectorTab = "params" | "telemetry" | "models" | "training";

export type WorkspaceMode = "compose" | "studio";

export const DEFAULT_COMPOSER: ComposerState = {
  engine_model: "ace_step",
  title: "",
  style: "indie pop, warm acoustic guitar, female vocals, uplifting, 110 bpm",
  lyrics:
    "[verse]\nCity lights are fading into gold\nEvery quiet story left untold\n[chorus]\nWe are dancing through the midnight rain\nNothing left to lose and all to gain",
  perf_mode: "cuda_perf",
  mem_saver: true,
  seed: 42,
  steps: 8,
  guidance: 1.0,
  auto_guidance: true,
  quantization: "q8_0",
  vae_precision: "f16",
  cot: "off",
  abc_override: "",
  semantic_max_tokens: 0,
  ar_lora: "",
  ar_lora_scale: 1.0,
  nar_lora: "",
  nar_lora_scale: 1.0,
  ace_variant: "xl_turbo_q8dit",
  ace_route: "text2music",
  duration_sec: -1,
  language: "en",
  bpm: null,
  keyscale: "",
  timesignature: "",
  negative_prompt: "",
  sampler_mode: "euler",
  enable_thinking: true,
  reference_audio: "",
  source_audio: "",
  track_name: "",
  repainting_start: 0,
  repainting_end: 10,
  repaint_mode: "balanced",
  repaint_strength: 0.5,
  audio_cover_strength: 1.0,
  ace_lora: "",
  ace_lora_scale: 1.0,
};

export interface PersistedUI {
  composer: ComposerState;
  batchCount: number;
  activeTrackId: string | null;
  volume: number;
  leftRailOpen: boolean;
  rightDrawerOpen: boolean;
  inspectorTab: InspectorTab;
  workspace: WorkspaceMode;
  projectId: string | null;
}

const DEFAULT_UI: PersistedUI = {
  composer: DEFAULT_COMPOSER,
  batchCount: 1,
  activeTrackId: null,
  volume: 0.9,
  leftRailOpen: true,
  rightDrawerOpen: true,
  inspectorTab: "params",
  workspace: "compose",
  projectId: null,
};

export function loadPersistedUI(): PersistedUI {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<PersistedUI>;
      return {
        composer: { ...DEFAULT_COMPOSER, ...(parsed.composer ?? {}) },
        batchCount:
          typeof parsed.batchCount === "number"
            ? Math.min(8, Math.max(1, Math.round(parsed.batchCount)))
            : 1,
        activeTrackId: parsed.activeTrackId ?? null,
        volume: typeof parsed.volume === "number" ? Math.min(1, Math.max(0, parsed.volume)) : 0.9,
        leftRailOpen: parsed.leftRailOpen ?? true,
        rightDrawerOpen: parsed.rightDrawerOpen ?? true,
        inspectorTab: parsed.inspectorTab ?? "params",
        workspace: parsed.workspace === "studio" ? "studio" : "compose",
        projectId: typeof parsed.projectId === "string" ? parsed.projectId : null,
      };
    }

    for (const oldKey of LEGACY_KEYS) {
      const oldRaw = localStorage.getItem(oldKey);
      if (!oldRaw) continue;
      const old = JSON.parse(oldRaw) as Record<string, unknown>;
      if (old.composer && typeof old.composer === "object") {
        return {
          ...DEFAULT_UI,
          composer: { ...DEFAULT_COMPOSER, ...(old.composer as Partial<ComposerState>) },
          activeTrackId: (old.activeTrackId as string | null) ?? null,
          volume: typeof old.volume === "number" ? old.volume : 0.9,
        };
      }
      const migrated: Partial<ComposerState> = {};
      for (const k of Object.keys(DEFAULT_COMPOSER) as (keyof ComposerState)[]) {
        if (old[k] !== undefined && old[k] !== "") {
          (migrated as Record<string, unknown>)[k] = old[k];
        }
      }
      if (old.activeModel === "yue2" || old.activeModel === "ace_step") {
        migrated.engine_model = old.activeModel;
      }
      if (old.quantization === "fp8") migrated.quantization = "q8_0";
      if (old.quantization === "none") migrated.quantization = "bf16";
      return {
        ...DEFAULT_UI,
        composer: { ...DEFAULT_COMPOSER, ...migrated },
      };
    }
  } catch {
    // Ignore corrupt localStorage
  }
  return DEFAULT_UI;
}

export function savePersistedUI(state: PersistedUI): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Ignore storage quota errors
  }
}

export function clearPersistedUI(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
    for (const k of LEGACY_KEYS) localStorage.removeItem(k);
  } catch {
    // Ignore
  }
}
