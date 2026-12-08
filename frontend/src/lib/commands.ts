/**
 * Framework-free command parsing for the studio command bar.
 *
 * The UI builds a CommandContext from the current project and turns the
 * returned StudioCommand into an action. Nothing here touches React or the
 * audio engine, so it can be reasoned about (and tested) in isolation.
 */

export interface CommandContext {
  tracks: { id: string; name: string; kind: "audio" | "midi" }[];
  bpm: number;
  playheadSec: number;
}

export type StudioCommand =
  | { type: "rename-track"; trackId: string; name: string }
  | { type: "set-bpm"; bpm: number }
  | { type: "add-track"; name: string; kind: "audio" | "midi" }
  | { type: "mute-track"; trackId: string; muted: boolean }
  | { type: "solo-track"; trackId: string; soloed: boolean }
  | { type: "set-volume"; trackId: string; volume: number }
  | { type: "split"; at: number }
  | { type: "help" }
  | { type: "unknown"; message: string };

export const COMMAND_EXAMPLES: string[] = [
  "rename track 2 to Drums",
  "rename Drums to Beat",
  "bpm 128",
  "add track Bass",
  "add midi track Lead",
  "mute track 2",
  "unmute Drums",
  "solo Bass",
  "unsolo Bass",
  "volume Drums 0.5",
  "set volume of track 1 to 0.8",
  "split at 12.5",
  "split",
  "help",
];

type Track = CommandContext["tracks"][number];

type TrackResolution =
  | { ok: true; track: Track; index: number }
  | { ok: false; reason: string };

/** Words that may precede a track reference without being part of its name. */
const TRACK_PREFIXES = ["track", "the", "of"];

/** Words ignored when scoring how close an example is to the typed input. */
const HINT_STOP_WORDS = new Set([
  "a",
  "an",
  "and",
  "at",
  "of",
  "the",
  "to",
  "track",
  "tracks",
]);

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function stripQuotes(token: string): string {
  if (token.length < 2) return token;
  const first = token[0];
  const last = token[token.length - 1];
  if ((first === '"' && last === '"') || (first === "'" && last === "'")) {
    return token.slice(1, -1);
  }
  return token;
}

/**
 * Split on whitespace while keeping quoted names ("Bass Line") together and
 * dropping the surrounding quotes.
 */
function tokenize(input: string): string[] {
  const tokens: string[] = [];
  for (const match of input.matchAll(/"[^"]*"|'[^']*'|\S+/g)) {
    const token = stripQuotes(match[0]);
    if (token.length > 0) tokens.push(token);
  }
  return tokens;
}

function stripLeading(tokens: string[], prefixes: string[]): string[] {
  let start = 0;
  while (start < tokens.length) {
    const token = tokens[start];
    if (!prefixes.includes(token.toLowerCase())) break;
    start += 1;
  }
  return tokens.slice(start);
}

function join(tokens: string[]): string {
  return tokens.join(" ").trim();
}

function words(input: string): string[] {
  return input.toLowerCase().match(/[a-z]+/g) ?? [];
}

/** Pick the example that shares the most meaningful words with the input. */
function closestExample(input: string): string {
  const inputWords = new Set(words(input));
  let best = "help";
  let bestScore = 0;

  for (const example of COMMAND_EXAMPLES) {
    let score = 0;
    for (const word of new Set(words(example))) {
      if (inputWords.has(word) && !HINT_STOP_WORDS.has(word)) score += 1;
    }
    if (score > bestScore) {
      bestScore = score;
      best = example;
    }
  }

  return best;
}

function unknown(input: string, reason?: string): StudioCommand {
  const trimmed = input.trim();
  const base =
    reason ?? (trimmed.length > 0 ? `Didn't understand "${trimmed}".` : "Type a command first.");
  return { type: "unknown", message: `${base} Try "${closestExample(trimmed)}".` };
}

/**
 * Resolve a track reference: a 1-based index or a case-insensitive name
 * (exact match first, then a unique substring match).
 */
function resolveTrack(reference: string, context: CommandContext): TrackResolution {
  const ref = reference.trim();
  if (ref.length === 0) {
    return { ok: false, reason: "Missing track reference." };
  }

  if (/^\d+$/.test(ref)) {
    const position = Number(ref);
    const track = context.tracks[position - 1];
    if (position < 1 || position > context.tracks.length || !track) {
      const total = context.tracks.length;
      const range =
        total === 0 ? "this project has no tracks" : `this project has tracks 1-${total}`;
      return { ok: false, reason: `Track ${position} is out of range (${range}).` };
    }
    return { ok: true, track, index: position - 1 };
  }

  const needle = ref.toLowerCase();
  const exactIndex = context.tracks.findIndex(
    (track) => track.name.toLowerCase() === needle,
  );
  if (exactIndex >= 0) {
    const track = context.tracks[exactIndex];
    if (track) return { ok: true, track, index: exactIndex };
  }

  const matches = context.tracks
    .map((track, index) => ({ track, index }))
    .filter(({ track }) => track.name.toLowerCase().includes(needle));

  if (matches.length === 1) {
    const match = matches[0];
    if (match) return { ok: true, track: match.track, index: match.index };
  }

  if (matches.length > 1) {
    return {
      ok: false,
      reason: `"${ref}" matches several tracks: ${matches
        .map(({ track }) => track.name)
        .join(", ")}. Be more specific.`,
    };
  }

  const available = context.tracks.map((track) => track.name).join(", ");
  return {
    ok: false,
    reason: `No track named "${ref}".${available ? ` Available: ${available}.` : ""}`,
  };
}

function parseBpm(args: string[], input: string): StudioCommand {
  if (args.length === 0) {
    return unknown(input, "Tempo needs a number.");
  }
  const value = Number(args[args.length - 1]);
  if (!Number.isFinite(value) || value <= 0) {
    return unknown(input, "Tempo needs a positive number.");
  }
  return { type: "set-bpm", bpm: value };
}

function parseVolumeArgs(
  args: string[],
  context: CommandContext,
  input: string,
): StudioCommand {
  const toIndex = args.findIndex((token) => token.toLowerCase() === "to");
  const refTokens = toIndex >= 0 ? args.slice(0, toIndex) : args.slice(0, -1);
  const valueTokens = toIndex >= 0 ? args.slice(toIndex + 1) : args.slice(-1);

  if (valueTokens.length === 0) {
    return unknown(input, "Volume needs a number between 0 and 2.");
  }
  const value = Number(valueTokens[valueTokens.length - 1]);
  if (!Number.isFinite(value)) {
    return unknown(input, "Volume needs a number between 0 and 2.");
  }

  const reference = join(stripLeading(refTokens, TRACK_PREFIXES));
  if (reference.length === 0) {
    return unknown(input, "Volume needs a track and a value.");
  }

  const resolution = resolveTrack(reference, context);
  if (!resolution.ok) return unknown(input, resolution.reason);

  return {
    type: "set-volume",
    trackId: resolution.track.id,
    volume: clamp(value, 0, 2),
  };
}

function parseRename(
  args: string[],
  context: CommandContext,
  input: string,
): StudioCommand {
  const toIndex = args.findIndex((token) => token.toLowerCase() === "to");
  if (toIndex < 0) {
    return unknown(input, 'Renaming needs "to", as in "rename track 2 to Drums".');
  }

  const reference = join(stripLeading(args.slice(0, toIndex), ["track", "the"]));
  const name = join(args.slice(toIndex + 1));
  if (name.length === 0) {
    return unknown(input, "Renaming needs a new name.");
  }

  const resolution = resolveTrack(reference, context);
  if (!resolution.ok) return unknown(input, resolution.reason);

  return { type: "rename-track", trackId: resolution.track.id, name };
}

function parseAdd(args: string[], input: string): StudioCommand {
  let kind: "audio" | "midi" = "audio";
  let rest = args;

  const first = rest[0]?.toLowerCase();
  if (first === "midi" || first === "audio") {
    kind = first;
    rest = rest.slice(1);
  }

  const name = join(stripLeading(rest, ["track", "the"]));
  if (name.length === 0) {
    return unknown(input, "Name the new track.");
  }

  return { type: "add-track", name, kind };
}

function parseMute(
  muted: boolean,
  args: string[],
  context: CommandContext,
  input: string,
): StudioCommand {
  const resolution = resolveTrack(join(stripLeading(args, TRACK_PREFIXES)), context);
  if (!resolution.ok) return unknown(input, resolution.reason);
  return { type: "mute-track", trackId: resolution.track.id, muted };
}

function parseSolo(
  soloed: boolean,
  args: string[],
  context: CommandContext,
  input: string,
): StudioCommand {
  const resolution = resolveTrack(join(stripLeading(args, TRACK_PREFIXES)), context);
  if (!resolution.ok) return unknown(input, resolution.reason);
  return { type: "solo-track", trackId: resolution.track.id, soloed };
}

function parseSplit(
  args: string[],
  context: CommandContext,
  input: string,
): StudioCommand {
  if (args.length === 0) {
    const at = Number.isFinite(context.playheadSec)
      ? Math.max(0, context.playheadSec)
      : 0;
    return { type: "split", at };
  }

  const value = Number(args[args.length - 1]);
  if (!Number.isFinite(value) || value < 0) {
    return unknown(input, "Split needs a position in seconds.");
  }
  return { type: "split", at: value };
}

function parseSet(
  tokens: string[],
  context: CommandContext,
  input: string,
): StudioCommand {
  const sub = tokens[1]?.toLowerCase() ?? "";
  const args = tokens.slice(2);

  if (sub === "bpm" || sub === "tempo") return parseBpm(args, input);
  if (sub === "volume") return parseVolumeArgs(args, context, input);

  const label = sub.length > 0 ? `set ${sub}` : "set";
  return unknown(input, `Didn't understand "${label}".`);
}

/**
 * Parse a natural-language studio command.
 *
 * Phrasings are case-insensitive and tolerant of extra whitespace and quotes
 * around track names. Unrecognized input returns an `unknown` command with a
 * short hint instead of throwing.
 */
export function parseCommand(input: string, context: CommandContext): StudioCommand {
  const tokens = tokenize(input);
  if (tokens.length === 0) {
    return unknown(input);
  }

  const [head, ...rest] = tokens;
  const keyword = head.toLowerCase();

  switch (keyword) {
    case "help":
    case "?":
      return { type: "help" };
    case "rename":
      return parseRename(rest, context, input);
    case "bpm":
    case "tempo":
      return parseBpm(rest, input);
    case "set":
      return parseSet(tokens, context, input);
    case "add":
      return parseAdd(rest, input);
    case "mute":
      return parseMute(true, rest, context, input);
    case "unmute":
      return parseMute(false, rest, context, input);
    case "solo":
      return parseSolo(true, rest, context, input);
    case "unsolo":
      return parseSolo(false, rest, context, input);
    case "volume":
      return parseVolumeArgs(rest, context, input);
    case "split":
      return parseSplit(rest, context, input);
    default:
      return unknown(input);
  }
}
