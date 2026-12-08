import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Download,
  Layers,
  Loader2,
  Mic,
  Piano,
  Scissors,
  SlidersHorizontal,
  Upload,
  X,
} from "lucide-react";
import { api } from "../../api/client";
import { projectApi } from "../../api/projectClient";
import { AudioEngine } from "../../lib/audioEngine";
import type { StudioCommand } from "../../lib/commands";
import type { EffectConfig } from "../../lib/effects";
import type { SynthNote } from "../../lib/synth";
import {
  projectEnd,
  type AutomationLane,
  type AutomationPoint,
  type Project,
  type ProjectClip,
  type ProjectClipCreate,
  type ProjectClipPatch,
  type ProjectExportMode,
  type ProjectExportResult,
  type ProjectSummary,
  type ProjectTrackPatch,
  type TrackAutomation,
} from "../../types/project";
import type { Job } from "../../types/studio";
import { EffectsRack } from "./EffectsRack";
import { MixerPanel } from "./MixerPanel";
import { PianoRoll } from "./PianoRoll";
import { ProjectRail } from "./ProjectRail";
import { Timeline } from "./Timeline";
import { CommandBar } from "./CommandBar";
import { RecorderPanel } from "./RecorderPanel";

interface StudioWorkspaceProps {
  projectId: string | null;
  onProjectIdChange: (projectId: string | null) => void;
}

const MIN_SPLIT_SEC = 0.05;
const TRACK_PALETTE = ["#f97316", "#22d3ee", "#a78bfa", "#34d399", "#f472b6", "#facc15"];
const NOTE_DEBOUNCE_MS = 400;

const STEM_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "vocals", label: "Lead Vocals" },
  { value: "brass", label: "Brass" },
  { value: "backing_vocals", label: "Backing Vocals" },
  { value: "bass", label: "Bass" },
  { value: "drums", label: "Drums" },
  { value: "fx", label: "FX" },
  { value: "guitar", label: "Guitar" },
  { value: "keyboard", label: "Keys" },
  { value: "percussion", label: "Percussion" },
  { value: "strings", label: "Strings" },
  { value: "synth", label: "Synth" },
  { value: "woodwinds", label: "Woodwinds" },
];

const DEFAULT_STEMS = ["vocals", "drums", "bass"];

type EditorTab = "piano" | "effects" | "stems";

const EDITOR_TABS: Array<{ id: EditorTab; label: string; icon: typeof Piano }> = [
  { id: "piano", label: "Piano roll", icon: Piano },
  { id: "effects", label: "Effects", icon: SlidersHorizontal },
  { id: "stems", label: "Stems", icon: Layers },
];

interface StemJobEntry {
  jobId: string;
  sourceTrackId: string;
  stem: string;
  status: Job["status"] | "importing" | "imported";
  trackId: string | null;
  error: string | null;
}

interface PendingEdit {
  key: string;
  projectId: string;
  trackId: string;
  patch: ProjectTrackPatch;
  timer: number;
}

function stemChipStyle(status: StemJobEntry["status"]): {
  backgroundColor: string;
  color: string;
} {
  switch (status) {
    case "failed":
    case "cancelled":
      return {
        backgroundColor: "color-mix(in oklab, var(--color-err) 18%, transparent)",
        color: "var(--color-err)",
      };
    case "completed":
    case "imported":
      return {
        backgroundColor: "color-mix(in oklab, var(--color-ok) 18%, transparent)",
        color: "var(--color-ok)",
      };
    case "running":
    case "importing":
      return {
        backgroundColor: "color-mix(in oklab, var(--color-accent) 20%, transparent)",
        color: "var(--color-accent)",
      };
    default:
      return { backgroundColor: "var(--color-paper-3)", color: "var(--color-muted)" };
  }
}

function errorText(error: unknown): string {
  if (error instanceof Error && error.message) return error.message;
  return "Something went wrong";
}

export function StudioWorkspace({ projectId, onProjectIdChange }: StudioWorkspaceProps) {
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [projectsLoading, setProjectsLoading] = useState(true);
  const [project, setProject] = useState<Project | null>(null);
  const [projectLoading, setProjectLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedClipId, setSelectedClipId] = useState<string | null>(null);
  const [playhead, setPlayhead] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isBuffering, setIsBuffering] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState<ProjectExportResult | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<string | null>(null);
  const [editorTab, setEditorTab] = useState<EditorTab>("piano");
  const [selectedStems, setSelectedStems] = useState<string[]>(DEFAULT_STEMS);
  const [stemJobs, setStemJobs] = useState<StemJobEntry[]>([]);
  const [stemPolling, setStemPolling] = useState(false);
  const [splitting, setSplitting] = useState(false);
  const [recorderOpen, setRecorderOpen] = useState(false);

  const engineRef = useRef<AudioEngine | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastTickRef = useRef(0);
  const loadSeqRef = useRef(0);
  const stemJobsRef = useRef<StemJobEntry[]>([]);
  const projectEndRef = useRef(0);
  const midiFileRef = useRef<HTMLInputElement | null>(null);
  const pendingEditsRef = useRef(new Map<string, PendingEdit>());
  const projectIdRef = useRef<string | null>(projectId);
  const previousTrackRef = useRef<string | null>(null);
  const mountedRef = useRef(true);

  const reportError = useCallback((message: string) => setError(message), []);

  const syncSummary = useCallback((detail: Project) => {
    setProjects((prev) =>
      prev.map((summary) =>
        summary.id === detail.id
          ? {
              ...summary,
              name: detail.name,
              bpm: detail.bpm,
              track_count: detail.tracks.length,
              clip_count: detail.tracks.reduce((count, track) => count + track.clips.length, 0),
              duration: projectEnd(detail),
            }
          : summary,
      ),
    );
  }, []);

  const loadProjects = useCallback(async () => {
    setProjectsLoading(true);
    try {
      setProjects(await projectApi.list());
    } catch (e) {
      setError(errorText(e));
    } finally {
      setProjectsLoading(false);
    }
  }, []);

  const mergePendingEdits = useCallback((detail: Project): Project => {
    let merged = detail;
    for (const edit of pendingEditsRef.current.values()) {
      if (edit.projectId !== detail.id) continue;
      merged = {
        ...merged,
        tracks: merged.tracks.map((track) =>
          track.id === edit.trackId ? { ...track, ...edit.patch } : track,
        ),
      };
    }
    return merged;
  }, []);

  const loadProject = useCallback(async (id: string): Promise<Project | null> => {
    const seq = ++loadSeqRef.current;
    setProjectLoading(true);
    try {
      const detail = await projectApi.get(id);
      if (seq !== loadSeqRef.current) return null;
      // Drop pending edits for tracks that no longer exist on the server.
      for (const [key, edit] of Array.from(pendingEditsRef.current.entries())) {
        if (edit.projectId !== detail.id) continue;
        if (detail.tracks.some((track) => track.id === edit.trackId)) continue;
        window.clearTimeout(edit.timer);
        pendingEditsRef.current.delete(key);
      }
      // Keep optimistic debounced edits visible if a reload lands mid-window.
      setProject(mergePendingEdits(detail));
      syncSummary(detail);
      setSelectedClipId((prev) =>
        prev && detail.tracks.some((track) => track.clips.some((clip) => clip.id === prev))
          ? prev
          : null,
      );
      setSelectedTrackId((prev) =>
        prev && detail.tracks.some((track) => track.id === prev) ? prev : null,
      );
      return detail;
    } catch (e) {
      if (seq === loadSeqRef.current) setError(errorText(e));
      return null;
    } finally {
      if (seq === loadSeqRef.current) setProjectLoading(false);
    }
  }, [syncSummary, mergePendingEdits]);

  useEffect(() => {
    void loadProjects();
  }, [loadProjects]);

  useEffect(() => {
    if (!projectId) {
      loadSeqRef.current++;
      setProject(null);
      setProjectLoading(false);
      return;
    }
    void loadProject(projectId);
  }, [projectId, loadProject]);

  const getEngine = useCallback((): AudioEngine => {
    if (!engineRef.current) engineRef.current = new AudioEngine();
    return engineRef.current;
  }, []);

  const stopTick = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const tick = useCallback(function tickFrame() {
    const engine = engineRef.current;
    if (!engine) return;
    const now = performance.now();
    if (now - lastTickRef.current > 50) {
      lastTickRef.current = now;
      const limit = projectEndRef.current;
      const time = engine.currentTime;
      // Never let the displayed playhead overshoot the project end.
      setPlayhead(limit > 0 ? Math.min(time, limit) : time);
    }
    if (engine.isPlaying) {
      rafRef.current = requestAnimationFrame(tickFrame);
    }
  }, []);

  const projectLength = project ? projectEnd(project) : 0;

  useEffect(() => {
    projectEndRef.current = projectLength;
  }, [projectLength]);

  const startPlayback = useCallback(
    async (from: number) => {
      if (!project) return;
      const engine = getEngine();
      const end = projectEnd(project);
      setIsBuffering(true);
      try {
        const started = await engine.play(project, from, {
          masterGain: project.master_gain,
          onError: (message) => setError(message),
          onEnded: () => {
            setIsPlaying(false);
            setPlayhead(end);
            lastTickRef.current = 0;
            stopTick();
          },
        });
        if (!started) return;
        setIsPlaying(true);
        lastTickRef.current = 0;
        stopTick();
        rafRef.current = requestAnimationFrame(tick);
      } catch (e) {
        setError(errorText(e));
        setIsPlaying(false);
      } finally {
        setIsBuffering(false);
      }
    },
    [project, getEngine, tick, stopTick],
  );

  const togglePlay = useCallback(() => {
    if (!project || isBuffering) return;
    if (isPlaying) {
      const engine = engineRef.current;
      const position = engine ? engine.stop() : playhead;
      setPlayhead(position);
      setIsPlaying(false);
      stopTick();
      return;
    }
    void startPlayback(playhead >= projectLength - 0.01 ? 0 : playhead);
  }, [project, isPlaying, isBuffering, playhead, projectLength, startPlayback, stopTick]);

  const stopPlayback = useCallback(() => {
    engineRef.current?.stop();
    setIsPlaying(false);
    setPlayhead(0);
    stopTick();
  }, [stopTick]);

  const handleSeek = useCallback(
    (sec: number) => {
      const clamped = Math.max(0, sec);
      setPlayhead(clamped);
      if (!isPlaying) return;
      if (projectLength > 0 && clamped >= projectLength) {
        // Seeking past the end must stop the transport, not leave it stuck.
        engineRef.current?.stop();
        setIsPlaying(false);
        stopTick();
        return;
      }
      void startPlayback(clamped);
    },
    [isPlaying, projectLength, startPlayback, stopTick],
  );

  // Space toggles transport unless the user is typing or focused on a control.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat) return;
      const target = e.target as HTMLElement | null;
      if (
        target?.closest(
          "button, input, textarea, select, [contenteditable='true'], [role='button']",
        )
      ) {
        return;
      }
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [togglePlay]);

  // Push live mixer/effect changes into sounding voices (coalesced so rapid
  // effect-slider edits rebuild the chain once).
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !project) return;
    const timer = window.setTimeout(() => {
      engine.applyMix({
        masterGain: project.master_gain,
        tracks: project.tracks.map((track) => ({
          id: track.id,
          volume: track.volume,
          pan: track.pan,
          muted: track.muted,
          soloed: track.soloed,
          effects: track.effects ?? [],
        })),
      });
    }, 200);
    return () => window.clearTimeout(timer);
  }, [project]);

  useEffect(
    () => () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      engineRef.current?.destroy();
      engineRef.current = null;
    },
    [],
  );

  const haltPlayback = useCallback(() => {
    engineRef.current?.stop();
    setIsPlaying(false);
    stopTick();
  }, [stopTick]);

  const handleSelectProject = useCallback(
    (id: string) => {
      if (id === projectId) return;
      haltPlayback();
      setSelectedClipId(null);
      setSelectedTrackId(null);
      setPlayhead(0);
      setExportResult(null);
      onProjectIdChange(id);
    },
    [projectId, onProjectIdChange, haltPlayback],
  );

  const handleCreateProject = useCallback(
    async (name: string): Promise<boolean> => {
      setBusy(true);
      try {
        const created = await projectApi.create({ name });
        setProjects(await projectApi.list());
        setProject(created);
        setSelectedClipId(null);
        setSelectedTrackId(null);
        setPlayhead(0);
        setExportResult(null);
        onProjectIdChange(created.id);
        return true;
      } catch (e) {
        setError(errorText(e));
        return false;
      } finally {
        setBusy(false);
      }
    },
    [onProjectIdChange],
  );

  const handleRenameProject = useCallback(
    async (id: string, name: string): Promise<boolean> => {
      try {
        const updated = await projectApi.update(id, { name });
        setProjects((prev) =>
          prev.map((p) => (p.id === id ? { ...p, name: updated.name } : p)),
        );
        setProject((prev) =>
          prev && prev.id === id ? mergePendingEdits(updated) : prev,
        );
        return true;
      } catch (e) {
        setError(errorText(e));
        return false;
      }
    },
    [mergePendingEdits],
  );

  const handleDeleteProject = useCallback(
    async (id: string): Promise<boolean> => {
      try {
        await projectApi.remove(id);
        setProjects((prev) => prev.filter((p) => p.id !== id));
        if (projectId === id) {
          // The project is gone: drop its pending edits instead of PATCHing 404.
          for (const [key, edit] of Array.from(pendingEditsRef.current.entries())) {
            if (edit.projectId !== id) continue;
            window.clearTimeout(edit.timer);
            pendingEditsRef.current.delete(key);
          }
          haltPlayback();
          onProjectIdChange(null);
          setProject(null);
          setSelectedClipId(null);
          setSelectedTrackId(null);
          setPlayhead(0);
          setExportResult(null);
        }
        return true;
      } catch (e) {
        setError(errorText(e));
        return false;
      }
    },
    [projectId, onProjectIdChange, haltPlayback],
  );

  const runAction = useCallback(async (action: () => Promise<void>) => {
    setBusy(true);
    try {
      await action();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }, []);

  const reload = useCallback(async () => {
    if (projectId) await loadProject(projectId);
  }, [projectId, loadProject]);

  const handleAddTrack = useCallback(() => {
    void runAction(async () => {
      if (!projectId) return;
      const index = project?.tracks.length ?? 0;
      await projectApi.addTrack(projectId, {
        name: `Track ${index + 1}`,
        kind: "audio",
        color: TRACK_PALETTE[index % TRACK_PALETTE.length],
      });
      await reload();
    });
  }, [projectId, project, runAction, reload]);

  const handleAddMidiTrack = useCallback(() => {
    void runAction(async () => {
      if (!projectId) return;
      const index = project?.tracks.length ?? 0;
      const created = await projectApi.addTrack(projectId, {
        name: "Synth",
        kind: "midi",
        color: TRACK_PALETTE[index % TRACK_PALETTE.length],
      });
      await reload();
      setSelectedTrackId(created.id);
      setEditorTab("piano");
    });
  }, [projectId, project, runAction, reload]);

  const handleTrackPatch = useCallback(
    (trackId: string, patch: ProjectTrackPatch) => {
      void runAction(async () => {
        if (!projectId) return;
        await projectApi.updateTrack(projectId, trackId, patch);
        await reload();
      });
    },
    [projectId, runAction, reload],
  );

  const handleTrackDelete = useCallback(
    (trackId: string) => {
      void runAction(async () => {
        if (!projectId) return;
        await projectApi.deleteTrack(projectId, trackId);
        await reload();
      });
    },
    [projectId, runAction, reload],
  );

  const handleClipPatch = useCallback(
    (clipId: string, patch: ProjectClipPatch) => {
      void runAction(async () => {
        if (!projectId) return;
        let next = patch;
        // The backend rejects clips where fade_in + fade_out > duration, so
        // shrink fades when a trim / duration edit would make them overlap.
        const clip = project?.tracks
          .flatMap((track) => track.clips)
          .find((candidate) => candidate.id === clipId);
        if (clip) {
          const duration = next.duration_sec ?? clip.duration_sec;
          let fadeIn = next.fade_in ?? clip.fade_in;
          let fadeOut = next.fade_out ?? clip.fade_out;
          if (fadeIn + fadeOut > duration) {
            if (next.fade_in !== undefined && next.fade_out === undefined) {
              fadeIn = Math.max(0, duration - fadeOut);
            } else if (next.fade_out !== undefined && next.fade_in === undefined) {
              fadeOut = Math.max(0, duration - fadeIn);
            } else {
              const scale = duration > 0 ? duration / (fadeIn + fadeOut) : 0;
              fadeIn *= scale;
              fadeOut *= scale;
            }
            next = { ...next, fade_in: fadeIn, fade_out: fadeOut };
          }
        }
        await projectApi.updateClip(projectId, clipId, next);
        await reload();
      });
    },
    [projectId, project, runAction, reload],
  );

  const handleClipDelete = useCallback(
    (clipId: string) => {
      void runAction(async () => {
        if (!projectId) return;
        await projectApi.deleteClip(projectId, clipId);
        setSelectedClipId(null);
        await reload();
      });
    },
    [projectId, runAction, reload],
  );

  const handleSelectClip = useCallback(
    (clipId: string | null) => {
      setSelectedClipId(clipId);
      if (!clipId || !project) return;
      const track = project.tracks.find((candidate) =>
        candidate.clips.some((clip) => clip.id === clipId),
      );
      if (track) setSelectedTrackId(track.id);
    },
    [project],
  );

  const applyTrackLocal = useCallback((trackId: string, patch: ProjectTrackPatch) => {
    setProject((prev) =>
      prev
        ? {
            ...prev,
            tracks: prev.tracks.map((track) =>
              track.id === trackId ? { ...track, ...patch } : track,
            ),
          }
        : prev,
    );
  }, []);

  const selectedTrack = useMemo(
    () => project?.tracks.find((track) => track.id === selectedTrackId) ?? null,
    [project, selectedTrackId],
  );

  const selectedClip: ProjectClip | null = useMemo(() => {
    if (!project || !selectedClipId) return null;
    for (const track of project.tracks) {
      const clip = track.clips.find((candidate) => candidate.id === selectedClipId);
      if (clip) return clip;
    }
    return null;
  }, [project, selectedClipId]);

  const persistEdit = useCallback(
    async (edit: PendingEdit) => {
      if (mountedRef.current) setBusy(true);
      try {
        // projectId/trackId were captured when the edit was queued, so a pending
        // request can never target a different project than the one it came from.
        await projectApi.updateTrack(edit.projectId, edit.trackId, edit.patch);
        // Keep the optimistic value merged until the server confirms it, then
        // release the slot (a newer edit for the same key may have replaced it).
        if (pendingEditsRef.current.get(edit.key) === edit) {
          pendingEditsRef.current.delete(edit.key);
        }
      } catch (e) {
        if (pendingEditsRef.current.get(edit.key) === edit) {
          pendingEditsRef.current.delete(edit.key);
        }
        if (!mountedRef.current) return;
        setError(errorText(e));
        // Drop the optimistic value and re-sync from the server (other pending
        // edits are merged back in by loadProject).
        if (projectIdRef.current === edit.projectId) {
          await loadProject(edit.projectId);
        }
      } finally {
        if (mountedRef.current) setBusy(false);
      }
    },
    [loadProject],
  );

  const flushPendingEdits = useCallback(
    (filter?: (edit: PendingEdit) => boolean) => {
      for (const [key, edit] of Array.from(pendingEditsRef.current.entries())) {
        if (filter && !filter(edit)) continue;
        window.clearTimeout(edit.timer);
        pendingEditsRef.current.delete(key);
        void persistEdit(edit);
      }
    },
    [persistEdit],
  );

  const queueTrackEdit = useCallback(
    (
      trackId: string,
      field: "notes" | "effects" | "automation",
      patch: ProjectTrackPatch,
    ) => {
      if (!projectId) return;
      applyTrackLocal(trackId, patch);
      // One timer per project/track/field: editing another track never
      // cancels this edit.
      const key = `${projectId}:${trackId}:${field}`;
      const existing = pendingEditsRef.current.get(key);
      if (existing) window.clearTimeout(existing.timer);
      const edit: PendingEdit = {
        key,
        projectId,
        trackId,
        patch,
        timer: 0,
      };
      edit.timer = window.setTimeout(() => {
        const current = pendingEditsRef.current.get(key);
        if (current !== edit) return;
        void persistEdit(edit);
      }, NOTE_DEBOUNCE_MS);
      pendingEditsRef.current.set(key, edit);
    },
    [projectId, applyTrackLocal, persistEdit],
  );

  const handleNotesChange = useCallback(
    (notes: SynthNote[]) => {
      if (selectedTrackId) queueTrackEdit(selectedTrackId, "notes", { notes });
    },
    [selectedTrackId, queueTrackEdit],
  );

  const handleEffectsChange = useCallback(
    (effects: EffectConfig[]) => {
      if (selectedTrackId) queueTrackEdit(selectedTrackId, "effects", { effects });
    },
    [selectedTrackId, queueTrackEdit],
  );

  const handleAutomationChange = useCallback(
    (trackId: string, lane: AutomationLane, points: AutomationPoint[]) => {
      const track = project?.tracks.find((candidate) => candidate.id === trackId);
      if (!track) return;
      const automation: TrackAutomation =
        lane === "volume"
          ? { volume: points, pan: track.automation?.pan ?? [] }
          : { volume: track.automation?.volume ?? [], pan: points };
      queueTrackEdit(trackId, "automation", { automation });
    },
    [project, queueTrackEdit],
  );

  // Leaving a project flushes its pending edits (with their original project
  // id) rather than letting them fire under the new project.
  useEffect(() => {
    const previous = projectIdRef.current;
    projectIdRef.current = projectId;
    if (previous !== projectId) {
      flushPendingEdits((edit) => edit.projectId === previous);
    }
  }, [projectId, flushPendingEdits]);

  // Switching tracks flushes only that track's timers; other tracks' timers
  // keep running untouched.
  useEffect(() => {
    const previous = previousTrackRef.current;
    previousTrackRef.current = selectedTrackId;
    if (previous && previous !== selectedTrackId) {
      flushPendingEdits((edit) => edit.trackId === previous);
    }
  }, [selectedTrackId, flushPendingEdits]);

  // Flush on unmount so the last <400 ms of edits is not lost.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      flushPendingEdits();
    };
  }, [flushPendingEdits]);

  useEffect(() => {
    stemJobsRef.current = stemJobs;
  }, [stemJobs]);

  // Stem jobs belong to one project; switching projects abandons tracking.
  useEffect(() => {
    setStemJobs([]);
    setStemPolling(false);
    stemJobsRef.current = [];
  }, [projectId]);

  const toggleStem = useCallback((stem: string) => {
    setSelectedStems((prev) =>
      prev.includes(stem) ? prev.filter((item) => item !== stem) : [...prev, stem],
    );
  }, []);

  const handleSplitStems = useCallback(() => {
    void (async () => {
      if (!projectId || !selectedTrack) return;
      if (selectedTrack.clips.length === 0) {
        setError("The selected track has no audio clips to split.");
        return;
      }
      if (selectedStems.length === 0) {
        setError("Select at least one stem to split.");
        return;
      }
      setSplitting(true);
      try {
        const response = await projectApi.splitStems(
          projectId,
          selectedTrack.id,
          selectedStems,
        );
        const entries: StemJobEntry[] = response.jobs.map((job, index) => ({
          jobId: job.id,
          sourceTrackId: selectedTrack.id,
          stem: response.stems[index] ?? job.payload?.track_name ?? `Stem ${index + 1}`,
          status: job.status,
          trackId: job.track_id,
          error: job.error,
        }));
        stemJobsRef.current = entries;
        setStemJobs(entries);
        setStemPolling(true);
      } catch (e) {
        setError(errorText(e));
      } finally {
        setSplitting(false);
      }
    })();
  }, [projectId, selectedTrack, selectedStems]);

  // Poll /api/jobs every 2s while stems are queued/running, importing each
  // completed stem track back into the project.
  useEffect(() => {
    if (!stemPolling || !projectId) return;
    let cancelled = false;
    let busy = false;

    const poll = async () => {
      if (busy || cancelled) return;
      busy = true;
      try {
        const jobs = await api.listJobs();
        const byId = new Map(jobs.map((job) => [job.id, job]));
        const next: StemJobEntry[] = [];
        const toImport: Array<{ jobId: string; trackId: string; name: string }> = [];

        for (const entry of stemJobsRef.current) {
          if (entry.status === "importing" || entry.status === "imported") {
            next.push(entry);
            continue;
          }
          const job = byId.get(entry.jobId);
          if (!job) {
            // Jobs can be dismissed/cleared elsewhere; don't poll forever.
            next.push({ ...entry, status: "failed", error: "Job no longer available" });
            continue;
          }
          if (job.status === "completed" && job.track_id) {
            next.push({ ...entry, status: "importing", trackId: job.track_id });
            toImport.push({
              jobId: entry.jobId,
              trackId: job.track_id,
              name: job.payload?.track_name || entry.stem,
            });
          } else if (job.status === "failed" || job.status === "cancelled") {
            next.push({
              ...entry,
              status: job.status,
              error: job.error ?? "Job stopped",
            });
          } else {
            next.push({ ...entry, status: job.status });
          }
        }

        stemJobsRef.current = next;
        if (!cancelled) setStemJobs(next);

        for (const item of toImport) {
          try {
            await projectApi.importTrack(projectId, {
              track_id: item.trackId,
              track_name: item.name,
            });
            const updated = stemJobsRef.current.map((entry) =>
              entry.jobId === item.jobId
                ? { ...entry, status: "imported" as const }
                : entry,
            );
            stemJobsRef.current = updated;
            if (!cancelled) setStemJobs(updated);
          } catch (e) {
            const message = errorText(e);
            const updated = stemJobsRef.current.map((entry) =>
              entry.jobId === item.jobId
                ? { ...entry, status: "failed" as const, error: message }
                : entry,
            );
            stemJobsRef.current = updated;
            if (!cancelled) {
              setStemJobs(updated);
              setError(message);
            }
          }
        }

        if (toImport.length > 0 && !cancelled) await loadProject(projectId);

        const stillPending = stemJobsRef.current.some(
          (entry) =>
            entry.status === "queued" ||
            entry.status === "running" ||
            entry.status === "importing",
        );
        if (!stillPending && !cancelled) setStemPolling(false);
      } catch (e) {
        if (!cancelled) setError(errorText(e));
      } finally {
        busy = false;
      }
    };

    void poll();
    const timer = window.setInterval(() => {
      void poll();
    }, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [stemPolling, projectId, loadProject]);

  const handleImportTrack = useCallback(
    async (trackId: string, trackName?: string): Promise<boolean> => {
      if (!projectId) return false;
      setBusy(true);
      try {
        const detail = await projectApi.importTrack(projectId, {
          track_id: trackId,
          track_name: trackName,
        });
        setProject(mergePendingEdits(detail));
        syncSummary(detail);
        return true;
      } catch (e) {
        setError(errorText(e));
        return false;
      } finally {
        setBusy(false);
      }
    },
    [projectId, syncSummary, mergePendingEdits],
  );

  const ensureAudioTrackId = useCallback(async (): Promise<string> => {
    if (!projectId) throw new Error("Select a project first.");
    const audioTracks = project?.tracks.filter((track) => track.kind !== "midi") ?? [];
    // Never attach audio to a MIDI track: prefer the selected clip's audio
    // track, else any audio track, else create one.
    const selectedClipTrack = selectedClip
      ? audioTracks.find((track) => track.id === selectedClip.track_id)
      : undefined;
    const existing = selectedClipTrack?.id ?? audioTracks[0]?.id;
    if (existing) return existing;
    const created = await projectApi.addTrack(projectId, { name: "Audio", kind: "audio" });
    return created.id;
  }, [projectId, project, selectedClip]);

  const importAudioFile = useCallback(
    async (file: File): Promise<void> => {
      if (!projectId) throw new Error("Select a project first.");
      setBusy(true);
      try {
        const uploaded = await api.uploadAudio(file);
        const trackId = await ensureAudioTrackId();
        const body: ProjectClipCreate = {
          source: uploaded.path,
          start_sec: playhead,
          offset_sec: 0,
        };
        if (uploaded.duration > 0) body.duration_sec = uploaded.duration;
        await projectApi.addClip(projectId, trackId, body);
        await loadProject(projectId);
      } finally {
        setBusy(false);
      }
    },
    [projectId, playhead, ensureAudioTrackId, loadProject],
  );

  const handleUploadAudio = useCallback(
    (file: File) => {
      void importAudioFile(file).catch((e: unknown) => setError(errorText(e)));
    },
    [importAudioFile],
  );

  const handleRecorded = useCallback(
    async (file: File): Promise<void> => {
      try {
        await importAudioFile(file);
      } catch (e) {
        const message = errorText(e);
        setError(message);
        // RecorderPanel shows rejected messages inline as well.
        throw new Error(message);
      }
    },
    [importAudioFile],
  );

  const handleSplitClip = useCallback(
    (clipId: string, atSec: number) => {
      void runAction(async () => {
        if (!projectId || !project) return;
        const clip = project.tracks
          .flatMap((track) => track.clips)
          .find((candidate) => candidate.id === clipId);
        if (!clip) return;
        const clipEnd = clip.start_sec + clip.duration_sec;
        if (atSec <= clip.start_sec + MIN_SPLIT_SEC || atSec >= clipEnd - MIN_SPLIT_SEC) {
          setError("Place the playhead inside the selected clip to split it.");
          return;
        }
        const leftDuration = atSec - clip.start_sec;
        const rightDuration = clipEnd - atSec;
        await projectApi.updateClip(projectId, clip.id, {
          duration_sec: leftDuration,
          fade_in: Math.min(clip.fade_in, leftDuration),
          fade_out: 0,
        });
        try {
          await projectApi.addClip(projectId, clip.track_id, {
            source: clip.source,
            start_sec: atSec,
            offset_sec: clip.offset_sec + leftDuration,
            duration_sec: rightDuration,
            gain: clip.gain,
            fade_in: 0,
            fade_out: Math.min(clip.fade_out, rightDuration),
          });
        } finally {
          // Keep the UI truthful even if the second half failed to persist.
          await loadProject(projectId);
        }
      });
    },
    [projectId, project, runAction, loadProject],
  );

  const handleMasterGain = useCallback(
    (value: number) => {
      void runAction(async () => {
        if (!projectId) return;
        const updated = await projectApi.update(projectId, { master_gain: value });
        setProject(mergePendingEdits(updated));
      });
    },
    [projectId, runAction, mergePendingEdits],
  );

  const handleExport = useCallback(
    (mode: ProjectExportMode, range: { start_sec?: number; end_sec?: number }) => {
      void (async () => {
        if (!projectId) return;
        setExporting(true);
        try {
          setExportResult(
            await projectApi.exportProject(projectId, { ...range, mode }),
          );
        } catch (e) {
          setError(errorText(e));
        } finally {
          setExporting(false);
        }
      })();
    },
    [projectId],
  );

  const handleImportMidi = useCallback(
    (file: File) => {
      void (async () => {
        if (!projectId || !selectedTrackId) return;
        setBusy(true);
        try {
          await projectApi.importMidi(projectId, selectedTrackId, file);
          await loadProject(projectId);
        } catch (e) {
          setError(errorText(e));
        } finally {
          setBusy(false);
        }
      })();
    },
    [projectId, selectedTrackId, loadProject],
  );

  const getAnalyser = useCallback(
    () => engineRef.current?.getAnalyser() ?? null,
    [],
  );

  const handleSetBpm = useCallback(
    (bpm: number) => {
      void runAction(async () => {
        if (!projectId) return;
        const updated = await projectApi.update(projectId, { bpm });
        setProject(mergePendingEdits(updated));
        syncSummary(updated);
      });
    },
    [projectId, runAction, mergePendingEdits, syncSummary],
  );

  const handleAddNamedTrack = useCallback(
    (name: string, kind: "audio" | "midi") => {
      void runAction(async () => {
        if (!projectId) return;
        const created = await projectApi.addTrack(projectId, { name, kind });
        await reload();
        setSelectedTrackId(created.id);
        if (kind === "midi") setEditorTab("piano");
      });
    },
    [projectId, runAction, reload],
  );

  const clipIdAt = useCallback(
    (at: number): string | null => {
      if (!project) return null;
      const contains = (clip: ProjectClip) =>
        at > clip.start_sec && at < clip.start_sec + clip.duration_sec;
      if (selectedClipId) {
        const selected = project.tracks
          .flatMap((track) => track.clips)
          .find((clip) => clip.id === selectedClipId);
        if (selected && contains(selected)) return selected.id;
      }
      const onSelectedTrack = selectedTrack?.clips.find(contains);
      if (onSelectedTrack) return onSelectedTrack.id;
      return project.tracks.flatMap((track) => track.clips).find(contains)?.id ?? null;
    },
    [project, selectedClipId, selectedTrack],
  );

  const handleCommand = useCallback(
    (cmd: StudioCommand) => {
      switch (cmd.type) {
        case "rename-track":
          handleTrackPatch(cmd.trackId, { name: cmd.name });
          return;
        case "set-bpm":
          handleSetBpm(cmd.bpm);
          return;
        case "add-track":
          handleAddNamedTrack(cmd.name, cmd.kind);
          return;
        case "mute-track":
          handleTrackPatch(cmd.trackId, { muted: cmd.muted });
          return;
        case "solo-track":
          handleTrackPatch(cmd.trackId, { soloed: cmd.soloed });
          return;
        case "set-volume":
          handleTrackPatch(cmd.trackId, { volume: cmd.volume });
          return;
        case "split": {
          const clipId = clipIdAt(cmd.at);
          if (!clipId) {
            setError(`No clip at ${cmd.at.toFixed(2)}s to split.`);
            return;
          }
          handleSplitClip(clipId, cmd.at);
          return;
        }
        case "help":
        case "unknown":
          return;
      }
    },
    [handleTrackPatch, handleSetBpm, handleAddNamedTrack, clipIdAt, handleSplitClip],
  );

  const commandTracks = useMemo(
    () =>
      project?.tracks.map((track) => ({
        id: track.id,
        name: track.name,
        kind: track.kind === "midi" ? ("midi" as const) : ("audio" as const),
      })) ?? [],
    [project],
  );

  const handleDuplicateProject = useCallback(
    async (id: string): Promise<boolean> => {
      setBusy(true);
      try {
        haltPlayback();
        const copy = await projectApi.duplicateProject(id);
        setProjects(await projectApi.list());
        setProject(copy);
        setSelectedClipId(null);
        setSelectedTrackId(null);
        setPlayhead(0);
        setExportResult(null);
        onProjectIdChange(copy.id);
        return true;
      } catch (e) {
        setError(errorText(e));
        return false;
      } finally {
        setBusy(false);
      }
    },
    [haltPlayback, onProjectIdChange],
  );

  // Project switches must not keep transformed clip buffers alive.
  useEffect(() => {
    engineRef.current?.clearTransformedCache();
  }, [projectId]);

  const selectedClipTrack = useMemo(() => {
    if (!project || !selectedClip) return null;
    return project.tracks.find((track) => track.id === selectedClip.track_id) ?? null;
  }, [project, selectedClip]);

  const stemJobsForTrack = useMemo(
    () => stemJobs.filter((entry) => entry.sourceTrackId === selectedTrackId),
    [stemJobs, selectedTrackId],
  );

  return (
    <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
      {error && (
        <div
          role="alert"
          className="shrink-0 flex items-start gap-2 px-3 py-2 border-b kiln-seam"
          style={{
            backgroundColor: "color-mix(in oklab, var(--color-err) 14%, var(--color-paper))",
            color: "var(--color-ink)",
          }}
        >
          <AlertTriangle
            className="w-4 h-4 shrink-0 mt-0.5"
            style={{ color: "var(--color-err)" }}
          />
          <span className="text-xs flex-1 min-w-0 break-words">{error}</span>
          <button
            type="button"
            aria-label="Dismiss error"
            onClick={() => setError(null)}
            className="kiln-btn-ghost px-1.5"
            style={{ minHeight: 22 }}
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      <div className="flex-1 flex min-h-0 overflow-hidden">
        <ProjectRail
          projects={projects}
          activeProjectId={projectId}
          loading={projectsLoading}
          busy={busy}
          onSelect={handleSelectProject}
          onCreate={handleCreateProject}
          onRename={handleRenameProject}
          onDelete={handleDeleteProject}
          onDuplicate={handleDuplicateProject}
        />

        <div className="flex-1 min-w-0 flex flex-col min-h-0 relative">
          <Timeline
            project={project}
            loading={projectLoading && !project}
            busy={busy}
            selectedClipId={selectedClipId}
            selectedTrackId={selectedTrackId}
            playhead={playhead}
            isPlaying={isPlaying}
            isBuffering={isBuffering}
            exporting={exporting}
            exportResult={exportResult}
            onSelectClip={handleSelectClip}
            onSelectTrack={setSelectedTrackId}
            onAutomationChange={handleAutomationChange}
            onTogglePlay={togglePlay}
            onStop={stopPlayback}
            onSeek={handleSeek}
            onAddTrack={handleAddTrack}
            onAddMidiTrack={handleAddMidiTrack}
            onImportTrack={handleImportTrack}
            onUploadAudio={handleUploadAudio}
            onDeleteClip={handleClipDelete}
            onSplitClip={handleSplitClip}
            onUpdateClip={handleClipPatch}
            onExport={handleExport}
            onError={reportError}
          />

          {project && (
            <CommandBar
              tracks={commandTracks}
              bpm={project.bpm}
              playheadSec={playhead}
              onCommand={handleCommand}
              className="shrink-0 px-2 pb-2"
            />
          )}

          {project && (
            <section
              aria-label="Track editor"
              className="shrink-0 h-64 xl:h-72 flex flex-col min-h-0 border-t kiln-seam"
              style={{ backgroundColor: "var(--color-paper)" }}
            >
              <div className="h-9 shrink-0 flex items-center gap-2 px-2 border-b kiln-seam min-w-0">
                <div
                  role="tablist"
                  aria-label="Track editor tabs"
                  className="flex items-center gap-0.5 shrink-0"
                >
                  {EDITOR_TABS.map((tab, index) => {
                    const Icon = tab.icon;
                    const active = editorTab === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        role="tab"
                        id={`track-tab-${tab.id}`}
                        aria-label={`${tab.label} tab`}
                        aria-selected={active}
                        aria-controls={active ? `track-panel-${tab.id}` : undefined}
                        tabIndex={active ? 0 : -1}
                        onClick={() => setEditorTab(tab.id)}
                        onKeyDown={(e) => {
                          if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
                          e.preventDefault();
                          const delta = e.key === "ArrowRight" ? 1 : -1;
                          const next =
                            EDITOR_TABS[
                              (index + delta + EDITOR_TABS.length) % EDITOR_TABS.length
                            ];
                          setEditorTab(next.id);
                          document.getElementById(`track-tab-${next.id}`)?.focus();
                        }}
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: 24 }}
                      >
                        <Icon className="w-3 h-3" />
                        <span className="hidden sm:inline">{tab.label}</span>
                      </button>
                    );
                  })}
                </div>

                <span
                  className="text-[11px] truncate min-w-0"
                  style={{ color: "var(--color-muted)" }}
                >
                  {selectedTrack ? selectedTrack.name : "Select a track in the timeline"}
                </span>

                {selectedTrack && (
                  <span
                    className="ml-auto text-[10px] kiln-figure shrink-0"
                    style={{ color: "var(--color-muted)" }}
                  >
                    {selectedTrack.kind === "midi"
                      ? `${selectedTrack.notes?.length ?? 0} notes`
                      : `${selectedTrack.clips.length} clips`}
                    {" · "}
                    {selectedTrack.effects?.length ?? 0} fx
                    {" · "}
                    {(selectedTrack.automation?.volume?.length ?? 0) +
                      (selectedTrack.automation?.pan?.length ?? 0)}{" "}
                    auto
                  </span>
                )}

                {selectedTrack?.kind === "midi" && projectId && (
                  <>
                    <input
                      ref={midiFileRef}
                      type="file"
                      accept=".mid,.midi,audio/midi"
                      className="hidden"
                      aria-label="Import MIDI file"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        e.target.value = "";
                        if (file) handleImportMidi(file);
                      }}
                    />
                    <button
                      type="button"
                      onClick={() => midiFileRef.current?.click()}
                      aria-label={`Import MIDI file into ${selectedTrack.name}`}
                      title="Import .mid"
                      className="kiln-btn-ghost px-1.5 shrink-0"
                      style={{ minHeight: 24 }}
                    >
                      <Upload className="w-3 h-3" />
                      <span className="hidden sm:inline">.mid</span>
                    </button>
                    <a
                      href={projectApi.exportMidiUrl(projectId, selectedTrack.id)}
                      download={`${selectedTrack.name || "track"}.mid`}
                      aria-label={`Export ${selectedTrack.name} as MIDI`}
                      title="Export .mid"
                      className="kiln-btn-ghost px-1.5 shrink-0"
                      style={{ minHeight: 24 }}
                    >
                      <Download className="w-3 h-3" />
                      <span className="hidden sm:inline">.mid</span>
                    </a>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => setRecorderOpen((v) => !v)}
                  aria-pressed={recorderOpen}
                  aria-expanded={recorderOpen}
                  aria-label="Toggle recorder panel"
                  title="Recorder"
                  className="kiln-btn-ghost px-1.5 shrink-0"
                  style={{ minHeight: 24 }}
                >
                  <Mic className="w-3 h-3" />
                </button>
              </div>

              <div className="flex-1 min-h-0">
                {!selectedTrack ? (
                  <div
                    className="h-full flex items-center justify-center px-4 text-center text-[11px]"
                    style={{ color: "var(--color-muted)" }}
                  >
                    Click a track lane header in the timeline to edit its piano roll,
                    effects or stems.
                  </div>
                ) : editorTab === "piano" ? (
                  <div
                    role="tabpanel"
                    id="track-panel-piano"
                    aria-labelledby="track-tab-piano"
                    className="h-full overflow-auto kiln-scroll p-2"
                  >
                    {selectedTrack.kind === "midi" ? (
                      <PianoRoll
                        notes={selectedTrack.notes ?? []}
                        onChange={handleNotesChange}
                        durationSec={Math.max(
                          8,
                          (selectedTrack.notes ?? []).reduce(
                            (end, note) => Math.max(end, note.start + note.duration),
                            0,
                          ) + 4,
                        )}
                        bpm={project.bpm}
                        playheadSec={playhead}
                        onSeek={handleSeek}
                      />
                    ) : (
                      <div
                        className="h-full flex items-center justify-center text-center text-[11px]"
                        style={{ color: "var(--color-muted)" }}
                      >
                        The piano roll is available for MIDI tracks. Add a MIDI track to
                        start drawing notes.
                      </div>
                    )}
                  </div>
                ) : editorTab === "effects" ? (
                  <div
                    role="tabpanel"
                    id="track-panel-effects"
                    aria-labelledby="track-tab-effects"
                    className="h-full p-2"
                  >
                    <EffectsRack
                      effects={selectedTrack.effects ?? []}
                      onChange={handleEffectsChange}
                      className="h-full kiln-well"
                    />
                  </div>
                ) : (
                  <div
                    role="tabpanel"
                    id="track-panel-stems"
                    aria-labelledby="track-tab-stems"
                    className="h-full overflow-y-auto kiln-scroll p-3 space-y-3"
                  >
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-[11px] font-medium">
                        Split “{selectedTrack.name}” into stems
                      </span>
                      <button
                        type="button"
                        onClick={handleSplitStems}
                        disabled={splitting || stemPolling || selectedTrack.clips.length === 0}
                        aria-label="Split selected track into stems"
                        className="kiln-btn-ember ml-auto"
                        style={{ minHeight: 28 }}
                      >
                        {splitting ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Scissors className="w-3.5 h-3.5" />
                        )}
                        Split stems
                      </button>
                    </div>

                    {selectedTrack.clips.length === 0 && (
                      <p className="text-[11px]" style={{ color: "var(--color-muted)" }}>
                        Stem splitting needs an audio clip on this track.
                      </p>
                    )}

                    <fieldset>
                      <legend
                        className="text-[10px] uppercase tracking-wider mb-1"
                        style={{ color: "var(--color-muted)" }}
                      >
                        Stems to extract
                      </legend>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-1">
                        {STEM_OPTIONS.map((option) => (
                          <label
                            key={option.value}
                            className="flex items-center gap-1.5 text-[11px] px-1 py-0.5 rounded cursor-pointer"
                          >
                            <input
                              type="checkbox"
                              checked={selectedStems.includes(option.value)}
                              onChange={() => toggleStem(option.value)}
                              className="w-3 h-3"
                              style={{ accentColor: "var(--color-accent)" }}
                            />
                            {option.label}
                          </label>
                        ))}
                      </div>
                    </fieldset>

                    {stemPolling && (
                      <div
                        className="flex items-center gap-1.5 text-[10px]"
                        style={{ color: "var(--color-muted)" }}
                        role="status"
                      >
                        <Loader2 className="w-3 h-3 animate-spin" />
                        Waiting for ACE extract jobs… polling every 2s
                      </div>
                    )}

                    {stemJobsForTrack.length > 0 && (
                      <div className="flex flex-wrap gap-1" aria-live="polite">
                        {stemJobsForTrack.map((entry) => (
                          <span
                            key={entry.jobId}
                            aria-label={`${entry.stem}: ${entry.status}`}
                            title={entry.error ?? undefined}
                            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] ${
                              entry.status === "running" || entry.status === "importing"
                                ? "animate-pulse"
                                : ""
                            }`}
                            style={stemChipStyle(entry.status)}
                          >
                            {(entry.status === "running" || entry.status === "importing") && (
                              <Loader2 className="w-2.5 h-2.5 animate-spin" />
                            )}
                            {entry.stem} · {entry.status}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </section>
          )}

          {project && recorderOpen && (
            <div className="absolute right-2 bottom-2 z-40 w-80 max-w-[calc(100%-1rem)]">
              <RecorderPanel onRecorded={handleRecorded} className="shadow-lg" />
            </div>
          )}
        </div>

        <MixerPanel
          project={project}
          selectedClip={selectedClip}
          selectedTrack={selectedClipTrack}
          onTrackPatch={handleTrackPatch}
          onTrackDelete={handleTrackDelete}
          onMasterGain={handleMasterGain}
          onClipPatch={handleClipPatch}
          onClipDelete={handleClipDelete}
          isPlaying={isPlaying}
          getAnalyser={getAnalyser}
        />
      </div>
    </div>
  );
}
