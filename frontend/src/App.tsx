import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api/client";
import { BottomStatusBar } from "./components/BottomStatusBar";
import { CenterStage } from "./components/CenterStage";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { TopTransportBar } from "./components/TopTransportBar";
import { TrackRail } from "./components/TrackRail";
import { StudioWorkspace } from "./components/studio/StudioWorkspace";
import { useStudioEvents } from "./hooks/useStudioEvents";
import {
  clearPersistedUI,
  loadPersistedUI,
  savePersistedUI,
  type InspectorTab,
  type PersistedUI,
} from "./lib/storage";
import type {
  ComposerState,
  Job,
  ModelCatalogItem,
  Preset,
  SystemStatus,
  Track,
} from "./types/studio";

export function App() {
  const initialUI = useMemo(() => loadPersistedUI(), []);
  const [persisted, setPersisted] = useState<PersistedUI>(initialUI);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [catalog, setCatalog] = useState<ModelCatalogItem[]>([]);
  const [logs, setLogs] = useState<string[]>([]);

  const [audioEl, setAudioEl] = useState<HTMLAudioElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const activeTrack = useMemo(
    () => tracks.find((t) => t.id === persisted.activeTrackId) ?? tracks[0] ?? null,
    [tracks, persisted.activeTrackId],
  );

  useEffect(() => {
    savePersistedUI(persisted);
  }, [persisted]);

  const refreshAll = useCallback(async () => {
    const [st, tr, jb, pr, md] = await Promise.all([
      api.getStatus(),
      api.listTracks(),
      api.listJobs(),
      api.listPresets(),
      api.getModels(),
    ]);
    setStatus(st);
    setTracks(tr);
    setJobs(jb);
    setPresets(pr);
    setCatalog(md.catalog);
  }, []);

  useEffect(() => {
    refreshAll().catch(() => {});
  }, [refreshAll]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.volume = persisted.volume;
    }
  }, [persisted.volume]);

  useEffect(() => {
    const el = audioRef.current;
    if (!el || !activeTrack) return;
    const desired = new URL(activeTrack.url, window.location.origin).href;
    if (el.src !== desired && el.currentSrc !== desired) {
      el.src = desired;
    }
  }, [activeTrack?.id, activeTrack?.url]);

  useStudioEvents({
    onEngineStatus: (s) => {
      setStatus((prev) =>
        prev
          ? { ...prev, ...s }
          : {
              ...s,
              backend: "cuda",
              gpu: { name: "NVIDIA RTX 5080", vram_total_mb: 16275, vram_free_mb: null },
              installed_packages: { yue2: {}, ace_step: {} },
              active_job: null,
              queued_count: 0,
              generating: false,
              gen_step: "",
              gen_progress: 0,
            },
      );
      if (s.ready) {
        api.getModels().then((m) => setCatalog(m.catalog)).catch(() => {});
      }
    },
    onJobQueued: (job) => {
      setJobs((prev) => [job, ...prev.filter((j) => j.id !== job.id)]);
    },
    onJobProgress: (patch) => {
      setJobs((prev) => prev.map((j) => (j.id === patch.id ? { ...j, ...patch } : j)));
    },
    onJobLog: (entry) => {
      setLogs((prev) => [...prev.slice(-140), entry.line]);
    },
    onJobCompleted: ({ job, track }) => {
      setJobs((prev) => prev.map((j) => (j.id === job.id ? job : j)));
      setTracks((prev) => [track, ...prev.filter((t) => t.id !== track.id)]);
      const el = audioRef.current;
      const shouldAutoplay = !el || el.paused;
      if (shouldAutoplay) {
        const desired = new URL(track.url, window.location.origin).href;
        if (el && el.src !== desired) {
          el.src = desired;
        }
        setPersisted((p) => ({ ...p, activeTrackId: track.id }));
        setTimeout(() => {
          const cur = audioRef.current;
          if (cur && cur.paused) {
            cur.play().catch(() => {});
          }
        }, 60);
      }
    },
    onJobFailed: (patch) => {
      setJobs((prev) =>
        prev.map((j) => (j.id === patch.id ? { ...j, ...patch, status: "failed" } : j)),
      );
    },
    onJobCancelled: (job) => {
      setJobs((prev) => prev.map((j) => (j.id === job.id ? job : j)));
    },
    onJobDismissed: ({ id }) => {
      setJobs((prev) => prev.filter((j) => j.id !== id));
    },
    onJobsCleared: ({ ids }) => {
      const idSet = new Set(ids);
      setJobs((prev) => prev.filter((j) => !idSet.has(j.id)));
    },
    onPackageInstalled: ({ catalog: nextCat }) => {
      setCatalog(nextCat);
      api.getStatus().then(setStatus).catch(() => {});
    },
  });

  const updateComposer = useCallback((patch: Partial<ComposerState>) => {
    setPersisted((prev) => ({
      ...prev,
      composer: { ...prev.composer, ...patch },
    }));
  }, []);

  const selectAndPlayTrack = useCallback((track: Track) => {
    setPersisted((prev) => ({ ...prev, activeTrackId: track.id }));
    const el = audioRef.current;
    if (el) {
      const target = new URL(track.url, window.location.origin).href;
      if (el.src !== target && el.currentSrc !== target) el.src = target;
      el.play().catch(() => {});
    }
  }, []);

  const togglePlay = useCallback(() => {
    const el = audioRef.current;
    if (!el || !activeTrack) return;
    if (el.paused) el.play().catch(() => {});
    else el.pause();
  }, [activeTrack]);

  useEffect(() => {
    if (persisted.workspace === "studio") {
      audioRef.current?.pause();
    }
  }, [persisted.workspace]);

  const activeQueueCount = jobs.filter(
    (j) => j.status === "queued" || j.status === "running",
  ).length;

  return (
    <div className="h-dvh flex flex-col overflow-hidden">
      <audio
        ref={(node) => {
          audioRef.current = node;
          setAudioEl(node);
        }}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => setIsPlaying(false)}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
      />

      <TopTransportBar
        status={status}
        track={activeTrack}
        isPlaying={isPlaying}
        currentTime={currentTime}
        duration={duration}
        volume={persisted.volume}
        activeQueueCount={activeQueueCount}
        leftRailOpen={persisted.leftRailOpen}
        rightDrawerOpen={persisted.rightDrawerOpen}
        workspace={persisted.workspace}
        onWorkspaceChange={(workspace) => setPersisted((p) => ({ ...p, workspace }))}
        onToggleLeftRail={() =>
          setPersisted((p) => ({ ...p, leftRailOpen: !p.leftRailOpen }))
        }
        onToggleRightDrawer={() =>
          setPersisted((p) => ({ ...p, rightDrawerOpen: !p.rightDrawerOpen }))
        }
        onTogglePlay={togglePlay}
        onSeek={(sec) => {
          if (audioRef.current) audioRef.current.currentTime = sec;
        }}
        onVolumeChange={(v) => setPersisted((p) => ({ ...p, volume: v }))}
        onOpenModels={() =>
          setPersisted((p) => ({
            ...p,
            rightDrawerOpen: true,
            inspectorTab: "models",
          }))
        }
      />

      {persisted.workspace === "studio" ? (
        <StudioWorkspace
          projectId={persisted.projectId}
          onProjectIdChange={(projectId) => setPersisted((p) => ({ ...p, projectId }))}
        />
      ) : !status?.ready ? (
        <div className="flex-1 flex items-center justify-center p-6">
          <div className="kiln-well max-w-md w-full p-8 text-center">
            <h1 className="kiln-display text-2xl mb-2">Warming up audio.cpp</h1>
            <p className="text-sm" style={{ color: "var(--color-muted)" }}>
              {status?.error
                ? `Engine error: ${status.error}`
                : status?.message ?? "Connecting to local CUDA backend..."}
            </p>
          </div>
        </div>
      ) : (
        <div className="flex-1 flex min-h-0 overflow-hidden">
          <InspectorDrawer
            open={persisted.rightDrawerOpen}
            onCloseMobile={() => setPersisted((p) => ({ ...p, rightDrawerOpen: false }))}
            tab={persisted.inspectorTab}
            onTabChange={(inspectorTab: InspectorTab) =>
              setPersisted((p) => ({ ...p, inspectorTab }))
            }
            composer={persisted.composer}
            onComposerChange={updateComposer}
            status={status}
            activeTrack={activeTrack}
            recentTracks={tracks}
            logs={logs}
            catalog={catalog}
            gpu={status?.gpu ?? null}
            onInstallModel={async (packageId) => {
              const res = await api.installModel(packageId);
              setCatalog(res.catalog);
              setStatus(await api.getStatus());
            }}
            onUnloadModels={async () => {
              await api.unloadModels();
            }}
            onResetSaved={() => {
              clearPersistedUI();
              window.location.reload();
            }}
          />

          <CenterStage
            composer={persisted.composer}
            onComposerChange={updateComposer}
            batchCount={persisted.batchCount}
            onBatchCountChange={(batchCount) =>
              setPersisted((p) => ({ ...p, batchCount }))
            }
            status={status}
            presets={presets}
            activeTrack={activeTrack}
            audioEl={audioEl}
            isPlaying={isPlaying}
            onTogglePlay={togglePlay}
            onQueueJob={async () => {
              if (persisted.batchCount > 1) {
                const res = await api.enqueueBatch(
                  persisted.composer,
                  persisted.batchCount,
                  "increment",
                );
                const ids = new Set(res.jobs.map((j) => j.id));
                setJobs((prev) => [...res.jobs.slice().reverse(), ...prev.filter((j) => !ids.has(j.id))]);
              } else {
                const job = await api.enqueueJob(persisted.composer);
                setJobs((prev) => [job, ...prev.filter((j) => j.id !== job.id)]);
              }
            }}
            onSavePreset={async (name) => {
              const saved = await api.savePreset({
                name,
                family: persisted.composer.engine_model,
                style: persisted.composer.style,
                lyrics: persisted.composer.lyrics,
                params: { bpm: persisted.composer.bpm },
              });
              setPresets((prev) => [...prev.filter((p) => p.id !== saved.id), saved]);
            }}
            onDeletePreset={async (id) => {
              await api.deletePreset(id);
              setPresets((prev) => prev.filter((p) => p.id !== id));
            }}
            onOpenInspectorParams={() =>
              setPersisted((p) => ({
                ...p,
                rightDrawerOpen: true,
                inspectorTab: "params",
              }))
            }
          />

          <TrackRail
            open={persisted.leftRailOpen}
            onCloseMobile={() => setPersisted((p) => ({ ...p, leftRailOpen: false }))}
            tracks={tracks}
            jobs={jobs}
            activeTrackId={activeTrack?.id ?? null}
            onSelectTrack={selectAndPlayTrack}
            onRemixTrack={(t) => {
              updateComposer({
                ...(t.params ?? {}),
                engine_model: t.family,
                style: t.style || persisted.composer.style,
                lyrics: t.lyrics || persisted.composer.lyrics,
                seed: t.seed,
                steps: t.steps,
                guidance: t.guidance,
              });
            }}
            onUseAsSource={(t) => {
              updateComposer({
                engine_model: "ace_step",
                ace_route: "cover",
                source_audio: `outputs/${t.filename}`,
              });
              setPersisted((p) => ({
                ...p,
                activeTrackId: t.id,
                rightDrawerOpen: true,
                inspectorTab: "params",
              }));
            }}
            onUseAsReference={(t) => {
              updateComposer({
                engine_model: "ace_step",
                reference_audio: `outputs/${t.filename}`,
              });
              setPersisted((p) => ({
                ...p,
                rightDrawerOpen: true,
                inspectorTab: "params",
              }));
            }}
            onToggleFavorite={async (t) => {
              const updated = await api.patchTrack(t.id, { favorite: !t.favorite });
              setTracks((prev) => prev.map((x) => (x.id === t.id ? updated : x)));
            }}
            onRenameTrack={async (t, title) => {
              const updated = await api.patchTrack(t.id, { title });
              setTracks((prev) => prev.map((x) => (x.id === t.id ? updated : x)));
            }}
            onDeleteTrack={async (t) => {
              await api.deleteTrack(t.id);
              setTracks((prev) => prev.filter((x) => x.id !== t.id));
            }}
            onCancelJob={async (jobId) => {
              const cancelled = await api.cancelJob(jobId);
              setJobs((prev) => prev.map((j) => (j.id === cancelled.id ? cancelled : j)));
            }}
            onCancelAllQueued={async () => {
              const res = await api.cancelQueuedJobs();
              const byId = new Map(res.jobs.map((j) => [j.id, j]));
              setJobs((prev) => prev.map((j) => byId.get(j.id) ?? j));
            }}
            onRetryJob={async (jobId, opts) => {
              const retried = await api.retryJob(jobId, opts);
              setJobs((prev) => [retried, ...prev.filter((j) => j.id !== retried.id)]);
            }}
            onRetryAllFailed={async () => {
              const res = await api.retryFailedJobs();
              const ids = new Set(res.jobs.map((j) => j.id));
              setJobs((prev) => [...res.jobs.slice().reverse(), ...prev.filter((j) => !ids.has(j.id))]);
            }}
            onDismissJob={async (jobId) => {
              await api.dismissJob(jobId);
              setJobs((prev) => prev.filter((j) => j.id !== jobId));
            }}
            onClearFailed={async () => {
              const res = await api.clearFailedJobs();
              const idSet = new Set(res.ids);
              setJobs((prev) => prev.filter((j) => !idSet.has(j.id)));
            }}
            onLoadJobToComposer={(job) => {
              updateComposer({ ...job.payload });
              setPersisted((p) => ({
                ...p,
                rightDrawerOpen: true,
                inspectorTab: "params",
              }));
            }}
          />
        </div>
      )}

      <BottomStatusBar
        status={status}
        jobs={jobs}
        logs={logs}
        onClearLogs={() => setLogs([])}
        onCancelJob={async (jobId) => {
          const cancelled = await api.cancelJob(jobId);
          setJobs((prev) => prev.map((j) => (j.id === cancelled.id ? cancelled : j)));
        }}
        onRetryJob={async (jobId) => {
          const retried = await api.retryJob(jobId);
          setJobs((prev) => [retried, ...prev.filter((j) => j.id !== retried.id)]);
        }}
        onOpenLibrary={() => setPersisted((p) => ({ ...p, leftRailOpen: true }))}
      />
    </div>
  );
}

export default App;
