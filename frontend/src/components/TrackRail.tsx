import { useMemo, useState } from "react";
import {
  AlertTriangle,
  Heart,
  Music2,
  Pencil,
  Play,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import type { Job, Track } from "../types/studio";

interface TrackRailProps {
  open: boolean;
  onCloseMobile: () => void;
  tracks: Track[];
  jobs: Job[];
  activeTrackId: string | null;
  onSelectTrack: (track: Track) => void;
  onRemixTrack: (track: Track) => void;
  onUseAsSource: (track: Track) => void;
  onUseAsReference: (track: Track) => void;
  onToggleFavorite: (track: Track) => void;
  onRenameTrack: (track: Track, title: string) => void;
  onDeleteTrack: (track: Track) => void;
  onCancelJob: (jobId: string) => Promise<void>;
  onCancelAllQueued: () => Promise<void>;
  onRetryJob: (jobId: string, opts?: { mem_saver?: boolean }) => Promise<void>;
  onRetryAllFailed: () => Promise<void>;
  onDismissJob: (jobId: string) => Promise<void>;
  onClearFailed: () => Promise<void>;
  onLoadJobToComposer: (job: Job) => void;
}

export function TrackRail({
  open,
  onCloseMobile,
  tracks,
  jobs,
  activeTrackId,
  onSelectTrack,
  onRemixTrack,
  onUseAsSource,
  onUseAsReference,
  onToggleFavorite,
  onRenameTrack,
  onDeleteTrack,
  onCancelJob,
  onCancelAllQueued,
  onRetryJob,
  onRetryAllFailed,
  onDismissJob,
  onClearFailed,
  onLoadJobToComposer,
}: TrackRailProps) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "favorites">("all");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [retryingId, setRetryingId] = useState<string | null>(null);
  const [retryingAll, setRetryingAll] = useState(false);
  const [cancellingId, setCancellingId] = useState<string | null>(null);

  const activeJobs = useMemo(
    () => jobs.filter((j) => j.status === "running" || j.status === "queued"),
    [jobs],
  );

  const stoppedJobs = useMemo(
    () => jobs.filter((j) => j.status === "failed" || j.status === "cancelled"),
    [jobs],
  );

  const failedCount = useMemo(
    () => stoppedJobs.filter((j) => j.status === "failed").length,
    [stoppedJobs],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return tracks.filter((t) => {
      if (filter === "favorites" && !t.favorite) return false;
      if (!q) return true;
      return (
        t.title.toLowerCase().includes(q) ||
        t.style.toLowerCase().includes(q) ||
        t.lyrics.toLowerCase().includes(q) ||
        t.filename.toLowerCase().includes(q)
      );
    });
  }, [tracks, query, filter]);

  if (!open) return null;

  return (
    <>
      <div
        className="fixed inset-0 z-30 lg:hidden"
        style={{ backgroundColor: "rgba(0, 0, 0, 0.6)" }}
        onClick={onCloseMobile}
      />

      <aside
        aria-label="Tracks and queue"
        className="fixed top-14 bottom-9 right-0 z-40 w-[300px] lg:static lg:inset-auto lg:w-[300px] shrink-0 border-l kiln-seam flex flex-col min-h-0"
        style={{ backgroundColor: "var(--color-paper)" }}
      >
        <div className="p-3 border-b kiln-seam flex flex-col gap-2.5 shrink-0">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Library ({tracks.length})</h2>
            <button
              type="button"
              onClick={onCloseMobile}
              className="kiln-btn-ghost px-2 lg:hidden"
              aria-label="Close library"
              style={{ minHeight: "28px" }}
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="relative">
            <Search
              className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              style={{ color: "var(--color-muted)" }}
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search tracks"
              aria-label="Search tracks"
              className="kiln-input w-full pl-8 pr-3 py-1.5 text-xs"
            />
          </div>

          <div className="flex gap-1.5">
            {(
              [
                ["all", "All"],
                ["favorites", "Favorites"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                aria-pressed={filter === id}
                onClick={() => setFilter(id)}
                className="kiln-btn-ghost px-3 text-xs"
                style={{ minHeight: "28px" }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {activeJobs.length > 0 && (
          <div className="p-3 border-b kiln-seam flex flex-col gap-2 shrink-0">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-medium" style={{ color: "var(--color-muted)" }}>
                Queue ({activeJobs.length})
              </span>
              {activeJobs.some((j) => j.status === "queued") && (
                <button
                  type="button"
                  onClick={onCancelAllQueued}
                  className="text-[11px] hover:underline"
                  style={{ color: "var(--color-muted)" }}
                >
                  Cancel queued
                </button>
              )}
            </div>
            {activeJobs.map((job) => (
              <div key={job.id} className="kiln-well p-2.5 flex flex-col gap-1.5">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-medium truncate">{job.title}</span>
                  <span className="kiln-figure text-xs shrink-0">{job.progress}%</span>
                </div>
                <div className="flex items-center justify-between gap-2 text-[11px]" style={{ color: "var(--color-muted)" }}>
                  <span className="truncate">{job.step}</span>
                  {(job.status === "queued" || job.status === "running") && (
                    <button
                      type="button"
                      disabled={cancellingId === job.id}
                      onClick={async () => {
                        setCancellingId(job.id);
                        try {
                          await onCancelJob(job.id);
                        } finally {
                          setCancellingId(null);
                        }
                      }}
                      className="underline shrink-0 disabled:opacity-50"
                      style={{ color: job.status === "running" ? "var(--color-err)" : undefined }}
                    >
                      {cancellingId === job.id ? "Cancelling..." : "Cancel"}
                    </button>
                  )}
                </div>
                <div
                  className="w-full h-1 rounded-full overflow-hidden"
                  style={{ backgroundColor: "var(--color-paper)" }}
                >
                  <div
                    className="h-full kiln-heat-bar"
                    style={{ width: `${Math.max(4, job.progress)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        )}

        {stoppedJobs.length > 0 && (
          <div className="p-3 border-b kiln-seam flex flex-col gap-2 shrink-0">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span
                className="font-medium inline-flex items-center gap-1.5"
                style={{ color: failedCount > 0 ? "var(--color-err)" : "var(--color-muted)" }}
              >
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                {failedCount > 0 ? `Failed / Cancelled (${stoppedJobs.length})` : `Cancelled (${stoppedJobs.length})`}
              </span>
              <div className="flex items-center gap-2.5">
                {failedCount > 0 && (
                  <button
                    type="button"
                    disabled={retryingAll}
                    onClick={async () => {
                      setRetryingAll(true);
                      try {
                        await onRetryAllFailed();
                      } finally {
                        setRetryingAll(false);
                      }
                    }}
                    className="text-[11px] hover:underline disabled:opacity-50"
                    style={{ color: "var(--color-accent)" }}
                  >
                    {retryingAll ? "Retrying..." : "Retry all"}
                  </button>
                )}
                <button
                  type="button"
                  onClick={onClearFailed}
                  className="text-[11px] hover:underline"
                  style={{ color: "var(--color-muted)" }}
                >
                  Clear
                </button>
              </div>
            </div>

            <div className="flex flex-col gap-2 max-h-56 overflow-y-auto kiln-scroll">
              {stoppedJobs.map((job) => {
                const isBusy = retryingId === job.id || retryingAll;
                const isCancelled = job.status === "cancelled";
                const memSaverOff = job.payload && job.payload.mem_saver === false;
                const errMsg = isCancelled
                  ? "Cancelled by user"
                  : job.error || job.step || "Generation failed";
                return (
                  <div key={job.id} className="kiln-well p-2.5 flex flex-col gap-1.5">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-medium truncate" title={job.title}>
                        {job.title}
                      </span>
                      <span
                        className="kiln-figure text-[11px] shrink-0"
                        style={{ color: isCancelled ? "var(--color-muted)" : "var(--color-err)" }}
                      >
                        {isCancelled ? "Cancelled" : job.progress > 0 ? `${job.progress}%` : "Failed"}
                      </span>
                    </div>
                    <p
                      className="text-[11px] leading-snug line-clamp-2"
                      style={{ color: "var(--color-muted)" }}
                      title={errMsg}
                    >
                      {errMsg}
                    </p>
                    <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={async () => {
                          setRetryingId(job.id);
                          try {
                            await onRetryJob(job.id);
                          } finally {
                            setRetryingId(null);
                          }
                        }}
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: "24px", color: "var(--color-accent)" }}
                        title="Retry this run with the same settings"
                      >
                        <RotateCcw className="w-3 h-3" />
                        {isBusy ? "Retrying..." : "Retry"}
                      </button>
                      {!isCancelled && memSaverOff && (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={async () => {
                            setRetryingId(job.id);
                            try {
                              await onRetryJob(job.id, { mem_saver: true });
                            } finally {
                              setRetryingId(null);
                            }
                          }}
                          className="kiln-btn-ghost px-2 text-[11px]"
                          style={{ minHeight: "24px" }}
                          title="Retry with Free phase buffers (mem_saver) enabled"
                        >
                          Mem Saver
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => onLoadJobToComposer(job)}
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: "24px" }}
                        title="Load settings into composer"
                      >
                        <SlidersHorizontal className="w-3 h-3" />
                        Edit
                      </button>
                      <button
                        type="button"
                        onClick={() => onDismissJob(job.id)}
                        className="kiln-btn-ghost px-1.5 text-[11px] ml-auto"
                        style={{ minHeight: "24px", color: "var(--color-muted)" }}
                        aria-label="Dismiss run"
                        title="Dismiss"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        <div className="flex-1 overflow-y-auto kiln-scroll min-h-0">
          {filtered.length === 0 ? (
            <div className="p-6 text-center text-xs" style={{ color: "var(--color-muted)" }}>
              No matching tracks.
            </div>
          ) : (
            <ul className="p-2 flex flex-col gap-1.5">
              {filtered.map((track) => {
                const isActive = track.id === activeTrackId;
                return (
                  <li
                    key={track.id}
                    className="p-2.5 rounded-xl transition-colors"
                    style={{
                      backgroundColor: isActive ? "var(--color-paper-2)" : "transparent",
                    }}
                  >
                    <div className="flex items-start gap-2.5">
                      <button
                        type="button"
                        onClick={() => onSelectTrack(track)}
                        className="relative w-11 h-11 rounded-lg overflow-hidden shrink-0 flex items-center justify-center"
                        style={{ backgroundColor: "var(--color-paper-3)" }}
                        title="Play track"
                      >
                        {track.cover_url ? (
                          <img
                            src={track.cover_url}
                            alt=""
                            width={44}
                            height={44}
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <Music2 className="w-4 h-4" style={{ color: "var(--color-muted)" }} />
                        )}
                      </button>

                      <div className="flex-1 min-w-0">
                        {editingId === track.id ? (
                          <form
                            onSubmit={(e) => {
                              e.preventDefault();
                              if (draftTitle.trim()) onRenameTrack(track, draftTitle.trim());
                              setEditingId(null);
                            }}
                          >
                            <input
                              autoFocus
                              value={draftTitle}
                              onChange={(e) => setDraftTitle(e.target.value)}
                              onBlur={() => setEditingId(null)}
                              className="kiln-input w-full px-2 py-1 text-xs"
                            />
                          </form>
                        ) : (
                          <button
                            type="button"
                            onClick={() => onSelectTrack(track)}
                            className="text-left w-full"
                          >
                            <div className="text-xs font-medium truncate">{track.title}</div>
                          </button>
                        )}

                        <div
                          className="flex items-center gap-2 text-[11px] mt-0.5"
                          style={{ color: "var(--color-muted)" }}
                        >
                          <span className="kiln-figure">{track.duration}s</span>
                          <span>{track.sample_rate} Hz</span>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => onToggleFavorite(track)}
                        aria-label={track.favorite ? "Remove from favorites" : "Favorite track"}
                        className="p-1 rounded shrink-0"
                        style={{ color: track.favorite ? "var(--color-accent)" : "var(--color-muted)" }}
                      >
                        <Heart className={`w-3.5 h-3.5 ${track.favorite ? "fill-current" : ""}`} />
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-1 mt-2">
                      <button
                        type="button"
                        onClick={() => onSelectTrack(track)}
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: "26px" }}
                        title="Play"
                      >
                        <Play className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onRemixTrack(track)}
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: "26px" }}
                        title="Load prompt and settings into composer"
                      >
                        <RotateCcw className="w-3 h-3" />
                        Remix
                      </button>
                      <button
                        type="button"
                        onClick={() => onUseAsSource(track)}
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: "26px" }}
                        title="Use as source audio for Cover / Edit"
                      >
                        <Wand2 className="w-3 h-3" />
                        Cover
                      </button>
                      <button
                        type="button"
                        onClick={() => onUseAsReference(track)}
                        className="kiln-btn-ghost px-2 text-[11px]"
                        style={{ minHeight: "26px" }}
                        title="Use as timbre reference"
                      >
                        Timbre
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingId(track.id);
                          setDraftTitle(track.title);
                        }}
                        className="kiln-btn-ghost px-1.5 text-[11px] ml-auto"
                        style={{ minHeight: "26px" }}
                        aria-label="Rename track"
                        title="Rename track"
                      >
                        <Pencil className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteTrack(track)}
                        className="kiln-btn-ghost px-1.5 text-[11px]"
                        style={{ minHeight: "26px", color: "var(--color-err)" }}
                        aria-label="Delete track"
                        title="Delete track"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </aside>
    </>
  );
}
