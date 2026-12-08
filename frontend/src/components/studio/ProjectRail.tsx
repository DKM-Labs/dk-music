import { useState } from "react";
import {
  Check,
  Copy,
  FolderPlus,
  Loader2,
  Music4,
  Pencil,
  Trash2,
  X,
} from "lucide-react";
import type { ProjectSummary } from "../../types/project";

interface ProjectRailProps {
  projects: ProjectSummary[];
  activeProjectId: string | null;
  loading: boolean;
  busy: boolean;
  onSelect: (projectId: string) => void;
  onCreate: (name: string) => Promise<boolean>;
  onRename: (projectId: string, name: string) => Promise<boolean>;
  onDelete: (projectId: string) => Promise<boolean>;
  onDuplicate: (projectId: string) => Promise<boolean>;
}

function fmtDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function ProjectRail({
  projects,
  activeProjectId,
  loading,
  busy,
  onSelect,
  onCreate,
  onRename,
  onDelete,
  onDuplicate,
}: ProjectRailProps) {
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  const submitCreate = async () => {
    if (pending) return;
    setPending(true);
    try {
      const ok = await onCreate(newName.trim() || "Untitled project");
      if (ok) {
        setCreating(false);
        setNewName("");
      }
    } catch {
      // Parent surfaces failures in the workspace error banner.
    } finally {
      setPending(false);
    }
  };

  const submitRename = async () => {
    if (!editingId || pending) return;
    const name = editName.trim();
    if (!name) return;
    setPending(true);
    try {
      const ok = await onRename(editingId, name);
      if (ok) setEditingId(null);
    } catch {
      // Parent surfaces failures in the workspace error banner.
    } finally {
      setPending(false);
    }
  };

  const submitDelete = async (projectId: string) => {
    if (pending) return;
    setPending(true);
    try {
      const ok = await onDelete(projectId);
      if (ok) setConfirmId(null);
    } catch {
      // Parent surfaces failures in the workspace error banner.
    } finally {
      setPending(false);
    }
  };

  const submitDuplicate = async (projectId: string) => {
    if (pending) return;
    setPending(true);
    try {
      await onDuplicate(projectId);
    } catch {
      // Parent surfaces failures in the workspace error banner.
    } finally {
      setPending(false);
    }
  };

  return (
    <aside
      aria-label="Project library"
      className="hidden md:flex w-60 shrink-0 flex-col border-r kiln-seam min-h-0"
      style={{ backgroundColor: "var(--color-paper)" }}
    >
      <div className="h-10 px-3 flex items-center justify-between gap-2 shrink-0">
        <span
          className="text-[11px] font-semibold uppercase tracking-wider"
          style={{ color: "var(--color-muted)" }}
        >
          Projects
        </span>
        <button
          type="button"
          onClick={() => setCreating((v) => !v)}
          aria-label={creating ? "Cancel new project" : "New project"}
          aria-expanded={creating}
          className="kiln-btn-ghost px-1.5"
          style={{ minHeight: 24 }}
        >
          {creating ? <X className="w-3.5 h-3.5" /> : <FolderPlus className="w-3.5 h-3.5" />}
        </button>
      </div>

      {creating && (
        <form
          className="px-2 pb-2 flex items-center gap-1 shrink-0"
          onSubmit={(e) => {
            e.preventDefault();
            void submitCreate();
          }}
        >
          <input
            autoFocus
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="Project name"
            aria-label="New project name"
            className="kiln-input flex-1 min-w-0 px-2 text-xs"
            style={{ minHeight: 28 }}
          />
          <button
            type="submit"
            aria-label="Create project"
            className="kiln-btn-ghost px-1.5"
            style={{ minHeight: 28 }}
            disabled={pending}
          >
            {pending ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
          </button>
        </form>
      )}

      <div className="flex-1 min-h-0 overflow-y-auto kiln-scroll px-2 pb-2">
        {loading && projects.length === 0 ? (
          <div
            className="flex items-center gap-2 px-2 py-3 text-xs"
            style={{ color: "var(--color-muted)" }}
          >
            <Loader2 className="w-3.5 h-3.5 animate-spin" /> Loading projects…
          </div>
        ) : projects.length === 0 ? (
          <div
            className="px-2 py-3 text-xs leading-relaxed"
            style={{ color: "var(--color-muted)" }}
          >
            No projects yet. Create one to start arranging tracks and clips.
          </div>
        ) : (
          <ul className="space-y-1">
            {projects.map((project) => {
              const active = project.id === activeProjectId;
              return (
                <li
                  key={project.id}
                  className="rounded-lg px-2 py-1.5"
                  style={{
                    backgroundColor: active ? "var(--color-paper-3)" : "transparent",
                    boxShadow: active
                      ? "inset 0 0 0 1px color-mix(in oklab, var(--color-accent) 45%, transparent)"
                      : undefined,
                  }}
                >
                  {editingId === project.id ? (
                    <form
                      className="flex items-center gap-1"
                      onSubmit={(e) => {
                        e.preventDefault();
                        void submitRename();
                      }}
                    >
                      <input
                        autoFocus
                        value={editName}
                        onChange={(e) => setEditName(e.target.value)}
                        aria-label={`Rename ${project.name}`}
                        className="kiln-input flex-1 min-w-0 px-2 text-xs"
                        style={{ minHeight: 26 }}
                      />
                      <button
                        type="submit"
                        aria-label="Save name"
                        className="kiln-btn-ghost px-1"
                        style={{ minHeight: 26 }}
                      >
                        <Check className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        aria-label="Cancel rename"
                        onClick={() => setEditingId(null)}
                        className="kiln-btn-ghost px-1"
                        style={{ minHeight: 26 }}
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </form>
                  ) : (
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => onSelect(project.id)}
                        aria-current={active ? "true" : undefined}
                        className="flex-1 min-w-0 text-left"
                      >
                        <div className="text-xs font-medium truncate flex items-center gap-1.5">
                          <Music4
                            className="w-3 h-3 shrink-0"
                            style={{ color: active ? "var(--color-accent)" : "var(--color-muted)" }}
                          />
                          <span className="truncate">{project.name}</span>
                        </div>
                        <div
                          className="text-[10px] truncate pl-[18px] kiln-figure"
                          style={{ color: "var(--color-muted)" }}
                        >
                          {project.bpm} BPM · {project.track_count} trk · {project.clip_count} clips ·{" "}
                          {fmtDuration(project.duration)}
                        </div>
                      </button>

                      <button
                        type="button"
                        aria-label={`Duplicate ${project.name}`}
                        onClick={() => void submitDuplicate(project.id)}
                        className="kiln-btn-ghost px-1"
                        style={{ minHeight: 22 }}
                        disabled={pending}
                      >
                        <Copy className="w-3 h-3" />
                      </button>

                      <button
                        type="button"
                        aria-label={`Rename ${project.name}`}
                        onClick={() => {
                          setEditingId(project.id);
                          setEditName(project.name);
                          setConfirmId(null);
                        }}
                        className="kiln-btn-ghost px-1"
                        style={{ minHeight: 22 }}
                      >
                        <Pencil className="w-3 h-3" />
                      </button>

                      {confirmId === project.id ? (
                        <>
                          <button
                            type="button"
                            aria-label={`Confirm delete ${project.name}`}
                            onClick={() => void submitDelete(project.id)}
                            className="kiln-btn-ghost px-1"
                            style={{ minHeight: 22, color: "var(--color-err)" }}
                            disabled={pending}
                          >
                            <Check className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            aria-label="Cancel delete"
                            onClick={() => setConfirmId(null)}
                            className="kiln-btn-ghost px-1"
                            style={{ minHeight: 22 }}
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          aria-label={`Delete ${project.name}`}
                          onClick={() => {
                            setConfirmId(project.id);
                            setEditingId(null);
                          }}
                          className="kiln-btn-ghost px-1"
                          style={{ minHeight: 22 }}
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div
        className="shrink-0 px-3 py-2 border-t kiln-seam text-[10px] leading-relaxed"
        style={{ color: "var(--color-muted)" }}
      >
        {busy ? (
          <span className="inline-flex items-center gap-1.5">
            <Loader2 className="w-3 h-3 animate-spin" /> Saving…
          </span>
        ) : (
          <span>{projects.length} project{projects.length === 1 ? "" : "s"} · stored locally</span>
        )}
      </div>
    </aside>
  );
}
