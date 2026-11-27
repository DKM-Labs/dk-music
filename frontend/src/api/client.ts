import type {
  ComposerState,
  GpuInfo,
  Job,
  ModelCatalogItem,
  Preset,
  SystemStatus,
  Track,
} from "../types/studio";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: string };
      if (data.detail) msg = data.detail;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  getStatus: () => jsonFetch<SystemStatus>("/api/status"),

  listTracks: (params?: { family?: string; favorite?: boolean; q?: string }) => {
    const sp = new URLSearchParams();
    if (params?.family && params.family !== "all") sp.set("family", params.family);
    if (params?.favorite) sp.set("favorite", "true");
    if (params?.q) sp.set("q", params.q);
    const qs = sp.toString();
    return jsonFetch<Track[]>(`/api/tracks${qs ? `?${qs}` : ""}`);
  },

  patchTrack: (id: string, body: { title?: string; favorite?: boolean; cover_url?: string }) =>
    jsonFetch<Track>(`/api/tracks/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  deleteTrack: (id: string) =>
    jsonFetch<{ deleted: boolean; id: string }>(`/api/tracks/${id}`, {
      method: "DELETE",
    }),

  listJobs: () => jsonFetch<Job[]>("/api/jobs"),

  enqueueJob: (payload: ComposerState) =>
    jsonFetch<Job>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  enqueueBatch: (
    payload: ComposerState,
    count: number,
    seedMode: "increment" | "random" = "increment",
  ) =>
    jsonFetch<{ count: number; jobs: Job[] }>("/api/jobs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, count, seed_mode: seedMode }),
    }),

  cancelJob: (id: string) =>
    jsonFetch<Job>(`/api/jobs/${id}`, {
      method: "DELETE",
    }),

  cancelQueuedJobs: () =>
    jsonFetch<{ cancelled: number; jobs: Job[] }>("/api/jobs/cancel-queued", {
      method: "POST",
    }),

  retryJob: (id: string, body?: { mem_saver?: boolean }) =>
    jsonFetch<Job>(`/api/jobs/${id}/retry`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    }),

  retryFailedJobs: () =>
    jsonFetch<{ retried: number; jobs: Job[] }>("/api/jobs/retry-failed", {
      method: "POST",
    }),

  dismissJob: (id: string) =>
    jsonFetch<{ dismissed: boolean; id: string }>(`/api/jobs/${id}/dismiss`, {
      method: "POST",
    }),

  clearFailedJobs: () =>
    jsonFetch<{ cleared: number; ids: string[] }>("/api/jobs/clear-failed", {
      method: "POST",
    }),

  listPresets: () => jsonFetch<Preset[]>("/api/presets"),

  savePreset: (body: {
    name: string;
    family: string;
    style: string;
    lyrics: string;
    params?: Record<string, unknown>;
  }) =>
    jsonFetch<Preset>("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  deletePreset: (id: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/presets/${id}`, {
      method: "DELETE",
    }),

  getModels: () =>
    jsonFetch<{
      catalog: ModelCatalogItem[];
      installed: SystemStatus["installed_packages"];
      gpu: GpuInfo;
    }>("/api/models"),

  installModel: (package_id: string) =>
    jsonFetch<{ ok: boolean; catalog: ModelCatalogItem[] }>("/api/models/install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ package_id }),
    }),

  unloadModels: () =>
    jsonFetch<{ ok: boolean; unloaded?: string[] }>("/api/models/unload", {
      method: "POST",
    }),

  uploadAudio: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return jsonFetch<{
      filename: string;
      path: string;
      original_format: string;
      converted: boolean;
      duration: number;
      sample_rate: number;
      channels: number;
    }>("/api/upload-audio", {
      method: "POST",
      body: form,
    });
  },
};
