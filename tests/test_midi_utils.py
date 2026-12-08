"""Tests for the dependency-free Standard MIDI File helpers."""
import struct

import pytest

from backend.midi_utils import (
    MidiNote,
    ParsedMidi,
    parse_midi_bytes,
    parse_midi_file,
    write_midi_bytes,
    write_midi_file,
)

_TICKS = 480


def _vlq(value: int) -> bytes:
    out = bytearray((value & 0x7F,))
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _header(fmt: int = 1, ntrks: int = 1, division: int = _TICKS) -> bytes:
    return b"MThd" + struct.pack(">IHHH", 6, fmt, ntrks, division)


def _track(events: bytes) -> bytes:
    return b"MTrk" + struct.pack(">I", len(events)) + events


def _meta(kind: int, payload: bytes = b"", delta: int = 0) -> bytes:
    return _vlq(delta) + bytes((0xFF, kind)) + _vlq(len(payload)) + payload


def _tempo(us_per_quarter: int, delta: int = 0) -> bytes:
    return _meta(0x51, us_per_quarter.to_bytes(3, "big"), delta)


def _note_on(pitch: int, velocity: int, delta: int = 0, channel: int = 0) -> bytes:
    return _vlq(delta) + bytes((0x90 | channel, pitch, velocity))


def _end(delta: int = 0) -> bytes:
    return _meta(0x2F, b"", delta)


def test_round_trip_two_tracks_with_chords_and_overlaps() -> None:
    bpm = 140.0
    tracks = [
        [
            MidiNote(60, 0.0, 1.0, 0.8),
            MidiNote(64, 0.0, 1.0, 0.6),  # chord with 60
            MidiNote(67, 0.5, 1.0, 1.0),  # overlaps both
        ],
        [
            MidiNote(36, 0.25, 0.5, 0.9),
            MidiNote(43, 1.0, 2.0, 0.5),
        ],
    ]

    parsed = parse_midi_bytes(write_midi_bytes(tracks, bpm=bpm, ticks_per_beat=960))

    assert isinstance(parsed, ParsedMidi)
    assert parsed.bpm == pytest.approx(bpm, rel=1e-3)
    assert parsed.ticks_per_beat == 960
    assert len(parsed.tracks) == len(tracks)
    for expected, actual in zip(tracks, parsed.tracks):
        assert len(actual) == len(expected)
        for want, got in zip(
            sorted(expected, key=lambda note: (note.midi, note.start_sec)),
            sorted(actual, key=lambda note: (note.midi, note.start_sec)),
        ):
            assert got.midi == want.midi
            assert got.start_sec == pytest.approx(want.start_sec, abs=0.002)
            assert got.duration_sec == pytest.approx(want.duration_sec, abs=0.002)
            assert got.velocity == pytest.approx(want.velocity, abs=0.01)


def test_tempo_change_mid_file_converts_later_notes() -> None:
    # 480 ticks per beat: one beat lasts 0.5 s at 120 BPM and 0.25 s at 240 BPM.
    events = (
        _tempo(500_000)
        + _note_on(60, 100)
        + _vlq(480) + bytes((0x80, 60, 0))
        + _tempo(250_000)
        + _note_on(62, 100)
        + _vlq(480) + bytes((0x80, 62, 0))
        + _end()
    )

    parsed = parse_midi_bytes(_header(fmt=0) + _track(events))

    assert parsed.bpm == pytest.approx(120.0)
    first = next(note for note in parsed.tracks[0] if note.midi == 60)
    second = next(note for note in parsed.tracks[0] if note.midi == 62)
    assert first.start_sec == pytest.approx(0.0)
    assert first.duration_sec == pytest.approx(0.5)
    assert second.start_sec == pytest.approx(0.5)
    assert second.duration_sec == pytest.approx(0.25)


def test_running_status_is_honoured() -> None:
    events = (
        _vlq(0) + bytes((0x90, 60, 100))
        + _vlq(0) + bytes((60, 100))  # running status: second note-on
        + _vlq(96) + bytes((60, 0))  # running status: note-off via velocity 0
        + _vlq(0) + bytes((60, 0))
        + _end()
    )

    parsed = parse_midi_bytes(_header(fmt=0) + _track(events))

    assert parsed.bpm == pytest.approx(120.0)
    assert len(parsed.tracks[0]) == 2
    assert all(note.midi == 60 for note in parsed.tracks[0])
    assert all(note.duration_sec == pytest.approx(0.1) for note in parsed.tracks[0])


def test_note_on_with_zero_velocity_closes_note() -> None:
    events = _note_on(67, 90) + _vlq(240) + bytes((0x90, 67, 0)) + _end()

    parsed = parse_midi_bytes(_header(fmt=0) + _track(events))

    assert len(parsed.tracks[0]) == 1
    note = parsed.tracks[0][0]
    assert note.duration_sec == pytest.approx(0.25)
    assert note.velocity == pytest.approx(90 / 127)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"MThd",
        b"RIFF" + struct.pack(">I", 4) + b"WAVE",
        _header() + _track(_vlq(0) + b"\x90\x3C"),  # missing velocity byte
        _header() + b"MTrk" + struct.pack(">I", 64),  # chunk length beyond data
        _header() + _track(b"\xFF\xFF\xFF\xFF\x01"),  # overlong VLQ
        b"MThd" + struct.pack(">I", 3) + b"\x00\x00\x00",  # header too short
        _header() + _track(_tempo(500_000)[:-1]),  # truncated tempo payload
        _header(fmt=2),  # unsupported format
    ],
    ids=[
        "empty",
        "header-id-only",
        "not-midi",
        "missing-velocity",
        "truncated-track",
        "overlong-vlq",
        "short-header",
        "truncated-meta",
        "format-2",
    ],
)
def test_malformed_or_truncated_data_raises_value_error(payload: bytes) -> None:
    with pytest.raises(ValueError):
        parse_midi_bytes(payload)


def test_smpte_division_is_rejected() -> None:
    payload = _header(fmt=0, ntrks=1, division=0xE728) + _track(_end())
    with pytest.raises(ValueError, match="SMPTE"):
        parse_midi_bytes(payload)


def test_empty_track_list_writes_a_valid_file() -> None:
    parsed = parse_midi_bytes(write_midi_bytes([]))
    assert parsed.tracks == []
    assert parsed.ticks_per_beat == 480
    assert parsed.bpm == pytest.approx(120.0)


def test_file_helpers_round_trip(tmp_path) -> None:
    target = tmp_path / "nested" / "song.mid"
    tracks = [[MidiNote(60, 0.0, 0.5, 0.75)]]

    assert write_midi_file(target, tracks, bpm=90) == target

    parsed = parse_midi_file(target)
    assert parsed.bpm == pytest.approx(90, rel=1e-3)
    assert parsed.tracks[0][0].midi == 60
    assert parsed.tracks[0][0].duration_sec == pytest.approx(0.5, abs=0.002)
