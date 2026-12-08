/**
 * DK Studio project contract v1.
 *
 * Mirrors the JSON returned by /api/projects. Clip `source` is a repo-relative
 * POSIX path under outputs/project_assets/<project_id>/ and is served by the
 * existing /outputs static mount.
 */
import type { EffectConfig } from "../lib/effects";
import type { SynthNote } from "../lib/synth";
import type { Job } from "./studio";

export interface ProjectClip {
  id: string;
  track_id: string;
  source: string;
  start_sec: number;
  offset_sec: number;
  duration_sec: number;
  gain: number;
  fade_in: number;
  fade_out: number;
  loop: boolean;
  reverse: boolean;
  pitch_semitones: number;
  created_at: string | number;
}

export interface AutomationPoint {
  t: number;
  v: number;
}

export interface TrackAutomation {
  volume: AutomationPoint[];
  pan: AutomationPoint[];
}

export type AutomationLane = "volume" | "pan";

export interface ProjectTrack {
  id: string;
  project_id: string;
  name: string;
  kind: string;
  color: string;
  volume: number;
  pan: number;
  muted: boolean;
  soloed: boolean;
  position: number;
  created_at: string | number;
  clips: ProjectClip[];
  effects: EffectConfig[];
  notes: SynthNote[];
  synth: Record<string, number | string>;
  automation: TrackAutomation;
}

export interface Project {
  id: string;
  name: string;
  bpm: number;
  sample_rate: number;
  master_gain: number;
  created_at: string | number;
  updated_at: string | number;
  duration: number;
  tracks: ProjectTrack[];
}

export interface ProjectSummary {
  id: string;
  name: string;
  bpm: number;
  track_count: number;
  clip_count: number;
  duration: number;
  updated_at: string | number;
}

export interface ProjectCreate {
  name?: string;
  bpm?: number;
}

export interface ProjectDuplicate {
  name?: string;
}

export interface ProjectPatch {
  name?: string;
  bpm?: number;
  master_gain?: number;
}

export interface ProjectTrackCreate {
  name?: string;
  kind?: string;
  color?: string;
}

export interface ProjectTrackPatch {
  name?: string;
  volume?: number;
  pan?: number;
  muted?: boolean;
  soloed?: boolean;
  position?: number;
  effects?: EffectConfig[];
  notes?: SynthNote[];
  synth?: Record<string, number | string>;
  automation?: TrackAutomation;
}

export interface ProjectClipCreate {
  source: string;
  start_sec: number;
  offset_sec?: number;
  duration_sec?: number;
  gain?: number;
  fade_in?: number;
  fade_out?: number;
}

export interface ProjectClipPatch {
  track_id?: string;
  start_sec?: number;
  offset_sec?: number;
  duration_sec?: number;
  gain?: number;
  fade_in?: number;
  fade_out?: number;
  loop?: boolean;
  reverse?: boolean;
  pitch_semitones?: number;
}

export type ProjectExportMode = "mix" | "stems";

export interface ProjectExportResult {
  filename: string;
  url: string;
  duration: number;
  mode?: ProjectExportMode;
  files?: string[];
  sample_rate?: number;
  channels?: number;
  size_mb?: number;
}

export interface DeletedResponse {
  deleted: boolean;
  id: string;
}

export interface SplitStemsResponse {
  stems: string[];
  jobs: Job[];
}

/** Playable URL for a clip source (repo-relative POSIX path or absolute URL). */
export function clipSourceUrl(source: string): string {
  if (!source) return "";
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(source)) return source;
  const posix = source.replace(/\\/g, "/");
  if (posix.startsWith("/")) return posix;
  return `/${posix.replace(/^\.\//, "")}`;
}

/** End of the last clip / MIDI note in the project (seconds). */
export function projectEnd(project: Project): number {
  let end = 0;
  for (const track of project.tracks) {
    for (const clip of track.clips) {
      end = Math.max(end, clip.start_sec + clip.duration_sec);
    }
    // The backend only renders notes for MIDI tracks; ignore stray notes.
    if (track.kind !== "midi") continue;
    for (const note of track.notes ?? []) {
      end = Math.max(end, note.start + note.duration);
    }
  }
  return end;
}
