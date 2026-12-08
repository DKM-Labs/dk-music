/**
 * ACE-Step 1.5 LoRA / LoKR training types for DK Music Studio.
 */

export interface SetupTask {
  status: "idle" | "running" | "completed" | "failed";
  action: "install_trainer" | "download_checkpoint" | null;
  variant: string | null;
  step: string;
  log_lines: string[];
  error: string | null;
  started_at: number | null;
  finished_at: number | null;
}

export interface TrainingVariantInfo {
  id: string;
  label: string;
  matches_gguf: string | null;
  shift: number;
  steps: number;
  installed: boolean;
}

export interface TrainingEnvironment {
  repo_dir: string;
  repo_installed: boolean;
  venv_ready: boolean;
  python_path: string | null;
  git_available: boolean;
  uv_available: boolean;
  checkpoints_dir: string;
  has_vae: boolean;
  has_text_encoder: boolean;
  core_ready: boolean;
  installed_variants: Record<string, boolean>;
  variants: TrainingVariantInfo[];
  setup_task: SetupTask;
}

export interface DatasetMetadata {
  custom_tag: string;
  tag_position: "prepend" | "append" | "replace";
  genre_ratio: number;
}

export interface DatasetSample {
  filename: string;
  audio_path: string;
  stem: string;
  caption: string;
  lyrics: string;
  genre: string;
  bpm: number | null;
  keyscale: string;
  timesignature: string;
  language: string;
  duration: number;
  is_instrumental: boolean;
  custom_tag?: string;
  preprocessed: boolean;
  ready: boolean;
}

export interface TrainDataset {
  name: string;
  exists: boolean;
  path?: string;
  tracks: number;
  preprocessed_count: number;
  preprocessed: boolean;
  ready: boolean;
  metadata: DatasetMetadata;
  samples: DatasetSample[];
}

export interface TrainRunRequest {
  dataset_name: string;
  run_name: string;
  checkpoint: string;
  adapter_type: "lora" | "lokr";
  rank: number;
  alpha: number;
  dropout: number;
  attention_type: "both" | "self" | "cross";
  target_modules: string[];
  learning_rate: number;
  epochs: number;
  batch_size: number;
  gradient_accumulation: number;
  warmup_steps: number;
  save_every: number;
  optimizer_type: "adamw" | "adamw8bit" | "adafactor" | "prodigy";
  scheduler_type: "cosine" | "cosine_restarts" | "linear" | "constant" | "constant_with_warmup";
  shift?: number;
  num_inference_steps?: number;
  cfg_ratio: number;
  gradient_checkpointing: boolean;
  offload_encoder: boolean;
  max_duration: number;
  seed: number;
  force_preprocess: boolean;
}

export interface LossPoint {
  step: number;
  loss: number;
}

export interface TrainRun {
  id: string;
  name: string;
  status: "queued" | "preprocessing" | "running" | "completed" | "failed" | "stopped";
  phase: string;
  dataset: string;
  checkpoint: string;
  /** Full params for training runs; preprocess-only runs store just checkpoint/max_duration. */
  params: Partial<TrainRunRequest> & { preprocess_only?: boolean };
  output_dir: string;
  output_adapter: string;
  run_dir: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  epoch: number;
  max_epochs: number;
  step: number;
  loss: number | null;
  loss_history?: LossPoint[];
  log_lines: string[];
  error: string | null;
}

export interface TrainAdapter {
  name: string;
  path: string;
  weight_file: string;
  kind: "lora" | "lokr" | "gguf";
  rank: number | null;
  alpha: number | null;
  size_mb: number;
  created_at: number;
  ready: boolean;
}
