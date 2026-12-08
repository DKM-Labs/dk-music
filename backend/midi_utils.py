"""Dependency-free Standard MIDI File (SMF) parsing and writing.

Only the Python standard library is used, so MIDI tracks can be imported into
and exported from the studio without an external sequencer package. Parsing
accepts format 0/1 files with ticks-per-quarter-note division, applies tempo
changes to build a seconds timeline, and pairs note-on/note-off events per
channel and pitch.
"""
from __future__ import annotations

import bisect
import struct
from dataclasses import dataclass
from pathlib import Path

_HEADER_ID = b"MThd"
_TRACK_ID = b"MTrk"
_DEFAULT_TEMPO_US = 500_000  # 120 BPM, the SMF default
_MAX_VLQ_BYTES = 4
_US_PER_MINUTE = 60_000_000


@dataclass(frozen=True)
class MidiNote:
    """A single note on the absolute timeline, with times in seconds."""

    midi: int
    start_sec: float
    duration_sec: float
    velocity: float = 1.0


@dataclass(frozen=True)
class ParsedMidi:
    """Decoded SMF contents: tempo, resolution and notes per track."""

    bpm: float
    ticks_per_beat: int
    tracks: list[list[MidiNote]]


class _Reader:
    """Bounds-checked big-endian reader; every failure is a ValueError."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    @property
    def at_end(self) -> bool:
        return self._pos >= len(self._data)

    def read(self, size: int) -> bytes:
        if size < 0 or self._pos + size > len(self._data):
            raise ValueError("Truncated MIDI data: unexpected end of input")
        chunk = self._data[self._pos : self._pos + size]
        self._pos += size
        return chunk

    def read_u8(self) -> int:
        return self.read(1)[0]

    def read_u16(self) -> int:
        return struct.unpack(">H", self.read(2))[0]

    def read_u32(self) -> int:
        return struct.unpack(">I", self.read(4))[0]

    def read_vlq(self) -> int:
        value = 0
        for _ in range(_MAX_VLQ_BYTES):
            byte = self.read_u8()
            value = (value << 7) | (byte & 0x7F)
            if not byte & 0x80:
                return value
        raise ValueError("Malformed MIDI data: variable-length quantity exceeds 4 bytes")


def parse_midi_bytes(data: bytes) -> ParsedMidi:
    """Parse Standard MIDI File bytes into a ParsedMidi.

    Raises:
        ValueError: if the data is not a well-formed format 0/1 SMF, or uses
            SMPTE time division (which has no ticks-per-beat resolution).
    """
    try:
        return _parse_midi(bytes(data))
    except ValueError:
        raise
    except (IndexError, struct.error, OverflowError) as exc:
        raise ValueError(f"Malformed MIDI data: {exc}") from exc


def parse_midi_file(path: str | Path) -> ParsedMidi:
    """Parse a Standard MIDI File from disk."""
    return parse_midi_bytes(Path(path).read_bytes())


def write_midi_bytes(
    tracks: list[list[MidiNote]],
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> bytes:
    """Encode note lists as a format 1 SMF with one MTrk per note list.

    A tempo meta event is written on the first track, every track gets a name
    and an end-of-track event, and note events are emitted in tick order.
    """
    if bpm <= 0:
        raise ValueError("bpm must be positive")
    if not 1 <= ticks_per_beat <= 0x7FFF:
        raise ValueError("ticks_per_beat must be between 1 and 32767")

    us_per_quarter = max(1, min(0xFFFFFF, int(round(_US_PER_MINUTE / bpm))))
    ticks_per_second = ticks_per_beat * bpm / 60.0

    out = bytearray(_HEADER_ID)
    out += struct.pack(">IHHH", 6, 1, len(tracks), ticks_per_beat)

    for index, notes in enumerate(tracks):
        # (tick, order, pitch, velocity); order 0 = note-off sorts before note-on.
        events: list[tuple[int, int, int, int]] = []
        for note in notes:
            if not 0 <= note.midi <= 127:
                raise ValueError(f"MIDI pitch out of range: {note.midi}")
            start = max(0.0, float(note.start_sec))
            duration = max(0.0, float(note.duration_sec))
            on_tick = int(round(start * ticks_per_second))
            off_tick = on_tick + max(1, int(round(duration * ticks_per_second)))
            velocity = max(1, min(127, int(round(note.velocity * 127))))
            events.append((on_tick, 1, note.midi, velocity))
            events.append((off_tick, 0, note.midi, 0))
        events.sort()

        payload = bytearray()
        if index == 0:
            payload += _encode_vlq(0) + b"\xFF\x51\x03" + us_per_quarter.to_bytes(3, "big")
        name = f"Track {index + 1}".encode("ascii")
        payload += _encode_vlq(0) + b"\xFF\x03" + _encode_vlq(len(name)) + name

        last_tick = 0
        for tick, order, pitch, velocity in events:
            payload += _encode_vlq(tick - last_tick)
            last_tick = tick
            if order == 0:
                payload += bytes((0x80, pitch, 0x40))
            else:
                payload += bytes((0x90, pitch, velocity))
        payload += _encode_vlq(0) + b"\xFF\x2F\x00"

        out += _TRACK_ID + struct.pack(">I", len(payload)) + payload

    return bytes(out)


def write_midi_file(
    path: str | Path,
    tracks: list[list[MidiNote]],
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> Path:
    """Write a format 1 SMF to disk and return the target path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(write_midi_bytes(tracks, bpm, ticks_per_beat))
    return target


def _parse_midi(data: bytes) -> ParsedMidi:
    reader = _Reader(data)
    if reader.remaining < 4 or reader.read(4) != _HEADER_ID:
        raise ValueError("Not a Standard MIDI File: missing MThd header")

    header_len = reader.read_u32()
    if header_len < 6:
        raise ValueError(f"Malformed MIDI header: declared length {header_len} is too short")
    header = _Reader(reader.read(header_len))
    fmt = header.read_u16()
    ntrks = header.read_u16()
    division = header.read_u16()

    if fmt not in (0, 1):
        raise ValueError(f"Unsupported MIDI format {fmt}: only formats 0 and 1 are supported")
    if division & 0x8000:
        raise ValueError(
            "SMPTE time division is not supported; use a MIDI file with ticks per quarter note"
        )
    ticks_per_beat = division & 0x7FFF
    if ticks_per_beat == 0:
        raise ValueError("Malformed MIDI header: ticks per beat must be positive")

    tempo_events: list[tuple[int, int]] = []
    raw_tracks: list[list[tuple[int, int, int, int]]] = []
    for _ in range(ntrks):
        chunk_id = reader.read(4)
        chunk_len = reader.read_u32()
        if chunk_id != _TRACK_ID:
            raise ValueError(f"Malformed MIDI file: expected MTrk chunk, found {chunk_id!r}")
        notes, tempos = _parse_track(_Reader(reader.read(chunk_len)))
        raw_tracks.append(notes)
        tempo_events.extend(tempos)
    if reader.remaining:
        raise ValueError(
            f"Malformed MIDI file: {reader.remaining} trailing bytes after {ntrks} track(s)"
        )

    tempo_map = _merge_tempo_events(tempo_events)
    bpm = _US_PER_MINUTE / tempo_map[0][1] if tempo_map else 120.0
    tick_to_sec = _make_tick_converter(tempo_map, ticks_per_beat)

    tracks: list[list[MidiNote]] = []
    for raw_notes in raw_tracks:
        converted = [
            MidiNote(
                midi=pitch,
                start_sec=tick_to_sec(on_tick),
                duration_sec=tick_to_sec(off_tick) - tick_to_sec(on_tick),
                velocity=max(1, min(velocity, 127)) / 127.0,
            )
            for on_tick, off_tick, pitch, velocity in raw_notes
        ]
        converted.sort(key=lambda note: (note.start_sec, note.midi))
        tracks.append(converted)

    return ParsedMidi(bpm=bpm, ticks_per_beat=ticks_per_beat, tracks=tracks)


def _parse_track(
    reader: _Reader,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int]]]:
    """Read one MTrk payload into notes ``(on, off, pitch, velocity)`` and tempos."""
    tick = 0
    running_status: int | None = None
    pending: dict[tuple[int, int], list[tuple[int, int]]] = {}
    notes: list[tuple[int, int, int, int]] = []
    tempos: list[tuple[int, int]] = []

    while not reader.at_end:
        tick += reader.read_vlq()
        status = reader.read_u8()
        first_data: int | None = None
        if status < 0x80:
            if running_status is None:
                raise ValueError("Malformed MIDI track: data byte before any status byte")
            first_data = status
            status = running_status

        if status == 0xFF:
            meta_type = reader.read_u8()
            length = reader.read_vlq()
            payload = reader.read(length)
            running_status = None
            if meta_type == 0x51:
                if length != 3:
                    raise ValueError(f"Malformed tempo meta event: expected 3 bytes, got {length}")
                tempo = int.from_bytes(payload, "big")
                if tempo == 0:
                    raise ValueError("Malformed tempo meta event: tempo must be positive")
                tempos.append((tick, tempo))
            elif meta_type == 0x2F:
                break
            continue

        if status in (0xF0, 0xF7):
            reader.read(reader.read_vlq())
            running_status = None
            continue
        if status >= 0xF0:
            raise ValueError(f"Unsupported MIDI status byte 0x{status:02X}")

        running_status = status
        kind = status & 0xF0
        channel = status & 0x0F
        data1 = first_data if first_data is not None else reader.read_u8()
        if kind in (0xC0, 0xD0):
            continue
        data2 = reader.read_u8()

        key = (channel, data1)
        if kind == 0x90 and data2 > 0:
            pending.setdefault(key, []).append((tick, data2))
        elif kind in (0x80, 0x90):
            stack = pending.get(key)
            if stack:
                on_tick, velocity = stack.pop()
                if tick > on_tick and data1 <= 127:
                    notes.append((on_tick, tick, data1, velocity))

    return notes, tempos


def _merge_tempo_events(tempo_events: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort tempo events by tick; the last event at a tick wins."""
    merged: list[tuple[int, int]] = []
    for tick, tempo in sorted(tempo_events, key=lambda item: item[0]):
        if merged and merged[-1][0] == tick:
            merged[-1] = (tick, tempo)
        else:
            merged.append((tick, tempo))
    return merged


def _make_tick_converter(
    tempo_map: list[tuple[int, int]], ticks_per_beat: int
):
    """Build a tick -> seconds function honouring tempo changes."""
    segments = list(tempo_map)
    if not segments or segments[0][0] > 0:
        segments.insert(0, (0, _DEFAULT_TEMPO_US))
    starts = [tick for tick, _ in segments]
    seconds = [0.0]
    for index in range(1, len(segments)):
        prev_tick, prev_tempo = segments[index - 1]
        seconds.append(
            seconds[-1]
            + (segments[index][0] - prev_tick) * prev_tempo / (ticks_per_beat * 1_000_000)
        )

    def convert(tick: int) -> float:
        index = bisect.bisect_right(starts, tick) - 1
        base_tick, tempo = segments[index]
        return seconds[index] + (tick - base_tick) * tempo / (ticks_per_beat * 1_000_000)

    return convert


def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI variable-length quantity."""
    if value < 0:
        raise ValueError("Variable-length quantity cannot be negative")
    buffer = bytearray((value & 0x7F,))
    value >>= 7
    while value:
        buffer.append((value & 0x7F) | 0x80)
        value >>= 7
    buffer.reverse()
    return bytes(buffer)
