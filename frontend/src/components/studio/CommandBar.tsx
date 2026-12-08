import {
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { CircleHelp, Terminal, X } from "lucide-react";
import {
  COMMAND_EXAMPLES,
  parseCommand,
  type CommandContext,
  type StudioCommand,
} from "../../lib/commands";

export interface CommandBarProps {
  tracks: CommandContext["tracks"];
  bpm: number;
  playheadSec: number;
  onCommand: (cmd: StudioCommand) => void;
  className?: string;
}

type FeedbackTone = "ok" | "error" | "info";

interface Feedback {
  tone: FeedbackTone;
  text: string;
}

const FEEDBACK_COLOR: Record<FeedbackTone, string> = {
  ok: "var(--color-ok)",
  error: "var(--color-err)",
  info: "var(--color-accent)",
};

function formatNumber(value: number): string {
  return Number.isInteger(value) ? String(value) : String(Number(value.toFixed(3)));
}

function trackRef(tracks: CommandBarProps["tracks"], trackId: string): string {
  const index = tracks.findIndex((track) => track.id === trackId);
  return index >= 0 ? `track ${index + 1}` : "track";
}

/** Human-readable feedback for the status line under the input. */
function describeCommand(
  command: StudioCommand,
  tracks: CommandBarProps["tracks"],
): Feedback {
  switch (command.type) {
    case "rename-track":
      return {
        tone: "ok",
        text: `Renamed ${trackRef(tracks, command.trackId)} to ${command.name}`,
      };
    case "set-bpm":
      return { tone: "ok", text: `Set tempo to ${formatNumber(command.bpm)} BPM` };
    case "add-track":
      return {
        tone: "ok",
        text: `Added ${command.kind} track "${command.name}"`,
      };
    case "mute-track":
      return {
        tone: "ok",
        text: `${command.muted ? "Muted" : "Unmuted"} ${trackRef(tracks, command.trackId)}`,
      };
    case "solo-track":
      return {
        tone: "ok",
        text: `${command.soloed ? "Soloed" : "Unsoloed"} ${trackRef(tracks, command.trackId)}`,
      };
    case "set-volume":
      return {
        tone: "ok",
        text: `Set volume of ${trackRef(tracks, command.trackId)} to ${formatNumber(command.volume)}`,
      };
    case "split":
      return { tone: "ok", text: `Split at ${formatNumber(command.at)}s` };
    case "help":
      return { tone: "info", text: "Showing command help" };
    case "unknown":
      return { tone: "error", text: command.message };
  }
}

/**
 * Compact, keyboard-first command bar for the studio.
 *
 * Controlled: the parent owns tracks/tempo/playhead state and receives every
 * parsed command through `onCommand`. Enter runs the command, Escape clears,
 * ArrowUp/ArrowDown walk the history, and `help` (or the Help button) opens the
 * example popover.
 */
export function CommandBar({
  tracks,
  bpm,
  playheadSec,
  onCommand,
  className,
}: CommandBarProps) {
  const [input, setInput] = useState("");
  const [history, setHistory] = useState<string[]>([]);
  const [historyIndex, setHistoryIndex] = useState(-1);
  const [helpOpen, setHelpOpen] = useState(false);
  const [feedback, setFeedback] = useState<Feedback | null>(null);

  const inputRef = useRef<HTMLInputElement | null>(null);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const draftRef = useRef("");
  const helpId = useId();
  const statusId = useId();

  // Close the help popover when clicking anywhere outside the command bar.
  useEffect(() => {
    if (!helpOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (target instanceof Node && rootRef.current && !rootRef.current.contains(target)) {
        setHelpOpen(false);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [helpOpen]);

  const run = (raw: string) => {
    const value = raw.trim();
    if (value.length === 0) return;

    const command = parseCommand(value, { tracks, bpm, playheadSec });
    setFeedback(describeCommand(command, tracks));
    if (command.type === "help") setHelpOpen(true);

    setHistory((previous) =>
      previous[previous.length - 1] === value ? previous : [...previous, value],
    );
    setHistoryIndex(-1);
    draftRef.current = "";
    setInput("");
    onCommand(command);
  };

  const browseHistory = (direction: -1 | 1) => {
    if (history.length === 0) return;

    if (direction === -1) {
      if (historyIndex === -1) {
        draftRef.current = input;
        const next = history.length - 1;
        setHistoryIndex(next);
        setInput(history[next]);
      } else if (historyIndex > 0) {
        const next = historyIndex - 1;
        setHistoryIndex(next);
        setInput(history[next]);
      }
      return;
    }

    if (historyIndex === -1) return;
    if (historyIndex < history.length - 1) {
      const next = historyIndex + 1;
      setHistoryIndex(next);
      setInput(history[next]);
    } else {
      setHistoryIndex(-1);
      setInput(draftRef.current);
    }
  };

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    setInput(event.target.value);
    setHistoryIndex(-1);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      setInput("");
      setHistoryIndex(-1);
      draftRef.current = "";
      setHelpOpen(false);
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      browseHistory(-1);
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      browseHistory(1);
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    run(input);
  };

  const pickExample = (example: string) => {
    setInput(example);
    setHistoryIndex(-1);
    setHelpOpen(false);
    inputRef.current?.focus();
  };

  const color = feedback ? FEEDBACK_COLOR[feedback.tone] : "var(--color-muted)";

  return (
    <div ref={rootRef} className={`relative ${className ?? ""}`}>
      {helpOpen && (
        <div
          id={helpId}
          role="region"
          aria-label="Command help"
          className="absolute bottom-full left-0 right-0 z-30 mb-2 kiln-well p-3"
          style={{ backgroundColor: "var(--color-paper-3)" }}
        >
          <div className="mb-2 flex items-center justify-between gap-2">
            <span
              className="text-[11px] font-semibold uppercase tracking-wider"
              style={{ color: "var(--color-muted)" }}
            >
              Command examples
            </span>
            <button
              type="button"
              aria-label="Close command help"
              onClick={() => setHelpOpen(false)}
              className="kiln-btn-ghost px-1.5"
              style={{ minHeight: 22 }}
            >
              <X className="h-3 w-3" aria-hidden="true" />
            </button>
          </div>
          <ul className="kiln-scroll grid max-h-60 gap-0.5 overflow-y-auto">
            {COMMAND_EXAMPLES.map((example) => (
              <li key={example}>
                <button
                  type="button"
                  onClick={() => pickExample(example)}
                  className="kiln-mono w-full rounded px-1.5 py-0.5 text-left text-[11px] transition-colors hover:bg-white/5"
                  style={{ color: "var(--color-ink-2)" }}
                >
                  {example}
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div
        className="kiln-well px-2.5 py-2"
        style={{ backgroundColor: "var(--color-paper-2)" }}
      >
        <form onSubmit={handleSubmit} className="flex items-center gap-1.5">
          <Terminal
            className="h-4 w-4 shrink-0"
            aria-hidden="true"
            style={{ color: "var(--color-accent)" }}
          />
          <input
            ref={inputRef}
            value={input}
            onChange={handleChange}
            onKeyDown={handleKeyDown}
            placeholder="Type a command (help)"
            aria-label="Command input"
            aria-describedby={statusId}
            autoComplete="off"
            autoCapitalize="off"
            spellCheck={false}
            className="kiln-input min-w-0 flex-1 px-2 text-xs"
            style={{ minHeight: 30 }}
          />
          <button
            type="button"
            onClick={() => setHelpOpen((open) => !open)}
            aria-label={helpOpen ? "Hide command help" : "Show command help"}
            aria-expanded={helpOpen}
            aria-controls={helpOpen ? helpId : undefined}
            className="kiln-btn-ghost shrink-0 px-2"
            style={{ minHeight: 30 }}
          >
            <CircleHelp className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden text-[11px] sm:inline">Help</span>
          </button>
        </form>

        <div
          id={statusId}
          role="status"
          aria-live="polite"
          className="mt-1 flex min-h-[16px] items-center gap-1.5 px-0.5 text-[11px]"
          style={{ color }}
        >
          <span
            aria-hidden="true"
            className="inline-block h-1.5 w-1.5 shrink-0 rounded-full"
            style={{ backgroundColor: color }}
          />
          <span className="truncate">
            {feedback ? feedback.text : 'Ready. Try "bpm 128" or "help".'}
          </span>
          {history.length > 0 && (
            <span
              aria-hidden="true"
              className="kiln-figure ml-auto shrink-0 text-[10px]"
              style={{ color: "var(--color-muted)" }}
            >
              ↑↓ history
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
