export type EngineModel = "ace_step" | "yue2";

export type AceRoute =
  | "text2music"
  | "cover"
  | "cover-nofsq"
  | "repaint"
  | "complete"
  | "lego"
  | "extract";

export interface ComposerState {
  engine_model: EngineModel;
  title: string;
  style: string;
  lyrics: string;
  perf_mode: "cuda_perf" | "off";
  mem_saver: boolean;
  seed: number;
  steps: number;
  guidance: number;
  auto_guidance: boolean;
  // YuE2
  quantization: "q8_0" | "q4_0" | "bf16";
  vae_precision: "f16" | "f32";
  cot: "off" | "melody" | "full";
  abc_override: string;
  semantic_max_tokens: number;
  ar_lora: string;
  ar_lora_scale: number;
  nar_lora: string;
  nar_lora_scale: number;
  // ACE-Step
  ace_variant: string;
  ace_route: AceRoute;
  duration_sec: number;
  language: string;
  bpm: number | null;
  keyscale: string;
  timesignature: string;
  negative_prompt: string;
  sampler_mode: "euler" | "heun";
  enable_thinking: boolean;
  reference_audio: string;
  source_audio: string;
  track_name: string;
  repainting_start: number;
  repainting_end: number;
  repaint_mode: "balanced" | "conservative" | "aggressive";
  repaint_strength: number;
  audio_cover_strength: number;
  ace_lora: string;
  ace_lora_scale: number;
}

export interface Track {
  id: string;
  filename: string;
  url: string;
  title: string;
  family: EngineModel;
  variant: string;
  route: string;
  style: string;
  lyrics: string;
  seed: number;
  steps: number;
  guidance: number;
  auto_guidance: boolean;
  duration: number;
  sample_rate: number;
  channels: number;
  size_mb: number;
  rtf: number | null;
  elapsed: number | null;
  abc_or_info: string;
  cover_url: string;
  params: Partial<ComposerState>;
  favorite: boolean;
  created_at: number;
}

export interface Job {
  id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  family: EngineModel;
  title: string;
  payload: ComposerState;
  progress: number;
  step: string;
  error: string | null;
  track_id: string | null;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
}

export interface Preset {
  id: string;
  name: string;
  family: EngineModel;
  style: string;
  lyrics: string;
  params: Record<string, unknown>;
  is_builtin: boolean;
  created_at: number;
}

export interface ModelCatalogItem {
  package_id: string;
  family: EngineModel;
  variant: string;
  display_name: string;
  size_gb: number;
  recommended: boolean;
  description: string;
  rel_path: string;
  installed: boolean;
}

export interface GpuInfo {
  name: string;
  vram_total_mb: number;
  vram_free_mb: number | null;
}

export interface EngineActivity {
  phase: "booting" | "ready" | "loading" | "generating" | "unloading" | "error" | string;
  detail: string;
  loaded_in_vram: boolean;
  last_log: string;
  last_elapsed: number | null;
}

export interface SystemStatus {
  ready: boolean;
  error: string | null;
  message: string;
  engine_version: string;
  backend: string;
  gpu: GpuInfo;
  installed_packages: {
    yue2: Record<string, boolean>;
    ace_step: Record<string, boolean>;
  };
  active_job: Job | null;
  queued_count: number;
  generating: boolean;
  gen_step: string;
  gen_progress: number;
  activity?: EngineActivity;
}
