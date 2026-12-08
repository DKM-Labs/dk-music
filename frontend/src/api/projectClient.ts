import type {
  DeletedResponse,
  Project,
  ProjectClip,
  ProjectClipCreate,
  ProjectClipPatch,
  ProjectCreate,
  ProjectDuplicate,
  ProjectExportMode,
  ProjectExportResult,
  ProjectPatch,
  ProjectSummary,
  ProjectTrack,
  ProjectTrackCreate,
  ProjectTrackPatch,
  SplitStemsResponse,
} from "../types/project";

const BASE = "/api/projects";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string" && data.detail) message = data.detail;
    } catch {
      // Response had no JSON body.
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

function send(method: "POST" | "PATCH", body?: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  };
}

function projectPath(projectId: string): string {
  return `${BASE}/${encodeURIComponent(projectId)}`;
}

function patchTrack(
  projectId: string,
  trackId: string,
  patch: ProjectTrackPatch,
): Promise<ProjectTrack> {
  return request<ProjectTrack>(
    `${projectPath(projectId)}/tracks/${encodeURIComponent(trackId)}`,
    send("PATCH", patch),
  );
}

export const projectApi = {
  list: () => request<ProjectSummary[]>(BASE),

  create: (body: ProjectCreate = {}) => request<Project>(BASE, send("POST", body)),

  duplicateProject: (projectId: string, name?: string) => {
    const body: ProjectDuplicate = name === undefined ? {} : { name };
    return request<Project>(`${projectPath(projectId)}/duplicate`, send("POST", body));
  },

  get: (projectId: string) => request<Project>(projectPath(projectId)),

  update: (projectId: string, patch: ProjectPatch) =>
    request<Project>(projectPath(projectId), send("PATCH", patch)),

  remove: (projectId: string) =>
    request<DeletedResponse>(projectPath(projectId), { method: "DELETE" }),

  addTrack: (projectId: string, body: ProjectTrackCreate = {}) =>
    request<ProjectTrack>(`${projectPath(projectId)}/tracks`, send("POST", body)),

  updateTrack: (projectId: string, trackId: string, patch: ProjectTrackPatch) =>
    request<ProjectTrack>(
      `${projectPath(projectId)}/tracks/${encodeURIComponent(trackId)}`,
      send("PATCH", patch),
    ),

  patchTrack,

  deleteTrack: (projectId: string, trackId: string) =>
    request<DeletedResponse>(
      `${projectPath(projectId)}/tracks/${encodeURIComponent(trackId)}`,
      { method: "DELETE" },
    ),

  splitStems: (projectId: string, trackId: string, stems: string[], seed?: number) =>
    request<SplitStemsResponse>(
      `${projectPath(projectId)}/tracks/${encodeURIComponent(trackId)}/split-stems`,
      send("POST", seed === undefined ? { stems } : { stems, seed }),
    ),

  addClip: (projectId: string, trackId: string, body: ProjectClipCreate) =>
    request<ProjectClip>(
      `${projectPath(projectId)}/tracks/${encodeURIComponent(trackId)}/clips`,
      send("POST", body),
    ),

  updateClip: (projectId: string, clipId: string, patch: ProjectClipPatch) =>
    request<ProjectClip>(
      `${projectPath(projectId)}/clips/${encodeURIComponent(clipId)}`,
      send("PATCH", patch),
    ),

  deleteClip: (projectId: string, clipId: string) =>
    request<DeletedResponse>(
      `${projectPath(projectId)}/clips/${encodeURIComponent(clipId)}`,
      { method: "DELETE" },
    ),

  importTrack: (projectId: string, body: { track_id: string; track_name?: string }) =>
    request<Project>(`${projectPath(projectId)}/import-track`, send("POST", body)),

  exportProject: (
    projectId: string,
    body: { start_sec?: number; end_sec?: number; mode?: ProjectExportMode } = {},
  ) => request<ProjectExportResult>(`${projectPath(projectId)}/export`, send("POST", body)),

  importMidi: (projectId: string, trackId: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<ProjectTrack>(
      `${projectPath(projectId)}/tracks/${encodeURIComponent(trackId)}/import-midi`,
      { method: "POST", body: form },
    );
  },

  exportMidiUrl: (projectId: string, trackId: string) =>
    `${projectPath(projectId)}/tracks/${encodeURIComponent(trackId)}/export-midi`,
};

export type ProjectApi = typeof projectApi;
