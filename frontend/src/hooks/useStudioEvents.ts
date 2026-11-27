import { useEffect, useRef } from "react";
import type { EngineActivity, GpuInfo, Job, ModelCatalogItem, Track } from "../types/studio";

export interface StudioEventHandlers {
  onJobQueued?: (job: Job) => void;
  onJobProgress?: (patch: Partial<Job> & { id: string }) => void;
  onJobLog?: (entry: { job_id: string; line: string; ts: number }) => void;
  onJobCompleted?: (payload: { job: Job; track: Track }) => void;
  onJobFailed?: (job: Partial<Job> & { id: string }) => void;
  onJobCancelled?: (job: Job) => void;
  onJobDismissed?: (payload: { id: string }) => void;
  onJobsCleared?: (payload: { ids: string[] }) => void;
  onEngineStatus?: (status: {
    ready: boolean;
    error: string | null;
    message: string;
    engine_version: string;
    gpu?: GpuInfo;
    activity?: EngineActivity;
  }) => void;
  onPackageInstalled?: (payload: { package_id: string; catalog: ModelCatalogItem[] }) => void;
}

export function useStudioEvents(handlers: StudioEventHandlers): void {
  const ref = useRef(handlers);
  ref.current = handlers;

  useEffect(() => {
    const es = new EventSource("/api/events");

    const bind = <T,>(event: string, fn?: (data: T) => void) => {
      es.addEventListener(event, (e) => {
        if (!fn) return;
        try {
          fn(JSON.parse((e as MessageEvent).data) as T);
        } catch {
          // Ignore malformed event payload
        }
      });
    };

    bind<Job>("job.queued", (d) => ref.current.onJobQueued?.(d));
    bind<Partial<Job> & { id: string }>("job.progress", (d) => ref.current.onJobProgress?.(d));
    bind<{ job_id: string; line: string; ts: number }>("job.log", (d) => ref.current.onJobLog?.(d));
    bind<{ job: Job; track: Track }>("job.completed", (d) => ref.current.onJobCompleted?.(d));
    bind<Partial<Job> & { id: string }>("job.failed", (d) => ref.current.onJobFailed?.(d));
    bind<Job>("job.cancelled", (d) => ref.current.onJobCancelled?.(d));
    bind<{ id: string }>("job.dismissed", (d) => ref.current.onJobDismissed?.(d));
    bind<{ ids: string[] }>("jobs.cleared", (d) => ref.current.onJobsCleared?.(d));
    bind<{ ready: boolean; error: string | null; message: string; engine_version: string }>(
      "engine.status",
      (d) => ref.current.onEngineStatus?.(d),
    );
    bind<{ package_id: string; catalog: ModelCatalogItem[] }>("package.installed", (d) =>
      ref.current.onPackageInstalled?.(d),
    );

    return () => {
      es.close();
    };
  }, []);
}
