/**
 * Training API client for /api/training/*.
 */
import type {
  DatasetMetadata,
  DatasetSample,
  SetupTask,
  TrainAdapter,
  TrainDataset,
  TrainingEnvironment,
  TrainRun,
  TrainRunRequest,
} from "../types/training";

function detailMessage(detail: unknown): string | null {
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) =>
        item && typeof item === "object" && "msg" in item ? String(item.msg) : String(item),
      )
      .filter(Boolean);
    return parts.length > 0 ? parts.join("; ") : null;
  }
  return null;
}

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: unknown };
      const detail = detailMessage(data.detail);
      if (detail) msg = detail;
    } catch {
      // ignore non-JSON body
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const trainingApi = {
  // Environment & setup
  getEnvironment: () => jsonFetch<TrainingEnvironment>("/api/training/environment"),
  runSetup: (action: "install_trainer" | "download_checkpoint", variant?: string) =>
    jsonFetch<SetupTask>("/api/training/setup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, variant }),
    }),

  // Datasets
  listDatasets: () => jsonFetch<TrainDataset[]>("/api/training/datasets"),
  createDataset: (name: string) =>
    jsonFetch<TrainDataset>("/api/training/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  getDataset: (name: string) =>
    jsonFetch<TrainDataset>(`/api/training/datasets/${encodeURIComponent(name)}`),
  patchDataset: (name: string, patch: Partial<DatasetMetadata>) =>
    jsonFetch<TrainDataset>(`/api/training/datasets/${encodeURIComponent(name)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
  deleteDataset: (name: string) =>
    jsonFetch<{ deleted: boolean; name: string }>(
      `/api/training/datasets/${encodeURIComponent(name)}`,
      { method: "DELETE" },
    ),
  uploadDatasetAudio: async (name: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return jsonFetch<TrainDataset>(
      `/api/training/datasets/${encodeURIComponent(name)}/upload`,
      { method: "POST", body: form },
    );
  },
  importLibraryTracks: (name: string, track_ids: string[]) =>
    jsonFetch<TrainDataset>(
      `/api/training/datasets/${encodeURIComponent(name)}/import-tracks`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ track_ids }),
      },
    ),
  patchSample: (
    name: string,
    filename: string,
    patch: Partial<
      Pick<
        DatasetSample,
        "caption" | "lyrics" | "genre" | "bpm" | "keyscale" | "timesignature" | "language" | "custom_tag" | "is_instrumental"
      >
    >,
  ) =>
    jsonFetch<TrainDataset>(
      `/api/training/datasets/${encodeURIComponent(name)}/samples/${encodeURIComponent(filename)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      },
    ),
  deleteSample: (name: string, filename: string) =>
    jsonFetch<TrainDataset>(
      `/api/training/datasets/${encodeURIComponent(name)}/samples/${encodeURIComponent(filename)}`,
      { method: "DELETE" },
    ),
  preprocessDataset: (name: string, checkpoint: string, max_duration = 240.0) =>
    jsonFetch<TrainRun>(
      `/api/training/datasets/${encodeURIComponent(name)}/preprocess`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ checkpoint, max_duration }),
      },
    ),

  // Runs
  listRuns: () => jsonFetch<TrainRun[]>("/api/training/runs"),
  startRun: (req: TrainRunRequest) =>
    jsonFetch<TrainRun>("/api/training/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }),
  stopRun: (id: string) =>
    jsonFetch<TrainRun>(`/api/training/runs/${encodeURIComponent(id)}/stop`, {
      method: "POST",
    }),
  deleteRun: (id: string) =>
    jsonFetch<{ deleted: boolean; id: string }>(
      `/api/training/runs/${encodeURIComponent(id)}`,
      { method: "DELETE" },
    ),

  // Adapters
  listAdapters: () => jsonFetch<TrainAdapter[]>("/api/training/adapters"),
  deleteAdapter: (name: string) =>
    jsonFetch<{ deleted: boolean; name: string }>(
      `/api/training/adapters/${encodeURIComponent(name)}`,
      { method: "DELETE" },
    ),
};
