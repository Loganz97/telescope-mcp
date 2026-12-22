import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import soundfile
from conftest import RATE, read_wav, tone, write_wav

from telescope_mcp import TelescopeError, compose, cuesheet, library, spotting, timecode


def test_drop_frame_labels_round_trip_around_every_minute():
    for name, nominal, skipped in (("29.97", 30, 2), ("59.94", 60, 4)):
        day = 24 * 6 * (600 * nominal - 9 * skipped)
        assert timecode.format_label(day - 1, name, True) == f"23:59:59;{nominal - 1}"
        per_minute = 60 * nominal - skipped
        for minute in range(24 * 60):
            for frames in range(minute * per_minute - 80, minute * per_minute + 400):
                if 0 <= frames < day:
                    label = timecode.format_label(frames, name, True)
                    assert timecode.parse_label(label, name, True) == (frames, [])


def test_labels_that_dont_exist_and_cues_at_every_rate():
    frames, notes = timecode.parse_label("00:12:00;00", "29.97", True)
    assert timecode.format_label(frames, "29.97", True) == "00:12:00;02"
    assert "00:12:00;02" in notes[0]
    with pytest.raises(TelescopeError, match="drop-frame"):
        timecode.parse_label("00:00:01;00", "29.97", False)
    for name, exact in timecode.RATES.items():
        nominal = round(exact)
        frames, _ = timecode.parse_label("00:12:04:00", name, False)
        assert frames == (12 * 60 + 4) * nominal
        assert timecode.sample_at(frames, name, 48000) == round(Fraction(frames) / exact * 48000)
    # Timecode and clock time differ at 23.976.
    assert timecode.sample_at(724 * 24, "23.976", 48000) == round(724.724 * 48000)
    assert timecode.parse_clock("12:04", "23.976")[0] == round(724 * Fraction(24000, 1001))


def click(seconds=1.0, at=0, channels=2, level=0.5):
    out = np.zeros((channels, round(seconds * RATE)), np.float32)
    out[:, at : at + 20] = level
    return out


@pytest.fixture
def clips(tmp_path):
    root = (tmp_path / "Lib").resolve()
    made = {
        "onset": click(),
        "peak": click(at=RATE // 2),
        "mono": click(channels=1),
        "rain": tone(4, 200, 0.2),
        "loud": tone(2, 100, 0.9),
        "silent": np.zeros((2, RATE), np.float32),
    }
    paths = {n: str(write_wav(root / f"{n}.wav", a, library="Base")) for n, a in made.items()}
    library.index_library(str(root))
    return paths


def sheet(cues, **settings):
    settings = {
        "frame_rate": "29.97",
        "drop_frame": True,
        "timeline_start": "01:00:00;00",
    } | settings
    return cuesheet.edit(
        "Scene",
        cuesheet.Settings(**settings),
        [cuesheet.CueChange(**cue) for cue in cues],
    )


def load(folder, row):
    return read_wav(Path(folder) / row["file"])[0]


def total(folder, result, length):
    """Every cue file laid at its time, the way an editor would place them."""
    out = np.zeros((2, length), np.float32)
    for row in result["cues"]:
        if "file" in row:
            data = load(folder, row)
            first = round(row["file_start_seconds"] * RATE)
            out[:, first : first + data.shape[1]] += data
    return out


def test_places_onsets_and_peaks_and_stems_match_cue_files(clips, tmp_path):
    sheet(
        [
            {"cue": 1, "at": "01:00:02;11", "sound": clips["onset"], "description": 'a "door" é'},
            {"cue": 2, "at": "01:00:05;07", "sound": clips["peak"], "align": "peak"},
            {"cue": 3, "at": "01:00:05;20", "sound": clips["mono"], "gain_db": -6},
            {"cue": 4, "at": "01:00:00;05", "sound": clips["peak"], "align": "peak",
             "track": "design", "alternates": [clips["onset"]]},
            {"cue": 5, "at": "01:00:00;00", "until": "01:00:15;00", "sound": clips["rain"],
             "track": "ambience"},
            {"cue": 6, "at": "01:00:03;00", "until": "01:00:03;15", "sound": clips["loud"],
             "track": "music", "fade_out": 0.1},
        ]
    )  # fmt: skip
    before = {p: Path(p).read_bytes() for p in clips.values()}
    result = spotting.export_timeline("Scene", str(tmp_path))
    folder = Path(result["folder"])
    assert folder.name == "Scene v01" and not (folder / spotting.MARKER).exists()
    stems = {name: read_wav(folder / name)[0] for name in result["stems"]}
    lengths = {data.shape[1] for data in stems.values()}
    assert len(lengths) == 1
    np.testing.assert_allclose(sum(stems.values()), total(folder, result, lengths.pop()), atol=4e-7)

    def cue_sample(label):
        frames = timecode.parse_label(label, "29.97", True)[0]
        start = timecode.parse_label("01:00:00;00", "29.97", True)[0]
        return timecode.sample_at(frames - start, "29.97", RATE)

    def first_sound(data, after):
        return after + int(np.argmax(np.abs(data[0, after:]) > 0.05))

    effects = stems["Stems/Effects.wav"]
    assert first_sound(effects, 0) == cue_sample("01:00:02;11")
    # The peak is what compose calls the loudest moment, the middle of the loudest 10 ms.
    first = cue_sample("01:00:04;00")
    loudest = compose.loudest_sample(effects[:, first : first + 2 * RATE], RATE)
    assert abs(first + loudest - cue_sample("01:00:05;07")) <= 1
    mono = effects[:, cue_sample("01:00:05;20") + 5]
    assert mono == pytest.approx([0.5 * 10 ** (-6 / 20)] * 2, abs=1e-4)
    assert any("too close to the start" in w for w in result["warnings"])
    assert any("Extended from 4.0 s" in w for w in result["warnings"])
    music = stems["Stems/Music.wav"]
    assert not music[:, cue_sample("01:00:03;15") :].any()
    assert result["alternates"] and (folder / result["alternates"][0]).is_file()
    assert {p: Path(p).read_bytes() for p in clips.values()} == before
    with open(result["cue_list"], encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert [r["cue"] for r in rows] == ["5", "4", "1", "6", "2", "3"]
    assert rows[0]["library"] == "Base" and rows[0]["change"] == "new"
    # Exported files can be opened by later calls.
    assert library.resolve(str(folder / "Stems" / "Effects.wav"))


def test_versions_changes_problems_and_shared_gain(clips, tmp_path):
    sheet(
        [
            {"cue": "1", "at": "01:00:01;00", "sound": clips["loud"], "gain_db": 6},
            {"cue": "2", "at": "01:00:04;00", "sound": clips["onset"], "track": "foley"},
            {"cue": "3", "at": "01:00:05;00", "description": "car"},
            {"cue": "4", "at": "01:00:06;00", "sound": clips["silent"]},
        ]
    )
    plan = spotting.export_timeline("Scene", str(tmp_path), check_only=True)
    assert plan["problems"] == ["Cue 3 has no sound yet.", "Cue 4 was left out: It's silent."]
    assert plan["lowered_by_db"] == pytest.approx(5.2, abs=0.1)
    assert not list(tmp_path.glob("Scene v*"))
    first = spotting.export_timeline("Scene", str(tmp_path))
    foley = read_wav(Path(first["folder"]) / "Stems/Foley.wav")[0]
    assert foley.max() == pytest.approx(0.5 * 10 ** (-first["lowered_by_db"] / 20), abs=3e-4)

    cuesheet.edit(
        "Scene",
        set_cues=[cuesheet.CueChange(cue="2", sound=clips["mono"])],
        remove_cues=["4"],
        shift=cuesheet.Shift(**{"from": "01:00:03;00", "frames": 30}),
    )
    second = spotting.export_timeline("Scene", str(tmp_path))
    assert Path(second["folder"]).name == "Scene v02"
    assert Path(first["folder"]).is_dir()
    changes = {row["cue"]: row["change"] for row in second["cues"]}
    assert changes == {"1": "unchanged", "2": "moved, replaced", "3": "moved"}
    assert second["removed_since_last_version"] == ["4"]


def test_a_long_export_continues_without_duplicates(clips, tmp_path, monkeypatch):
    monkeypatch.setattr(spotting, "BLOCK", 1 << 16)
    sheet(
        [
            {"cue": "1", "at": "01:00:01;00", "sound": clips["onset"]},
            {"cue": "2", "at": "01:00:00;00", "until": "01:00:20;00", "sound": clips["rain"],
             "track": "ambience"},
        ]
    )  # fmt: skip
    whole = spotting.export_timeline("Scene", str(tmp_path))
    monkeypatch.setattr(spotting, "TIME_BUDGET", 0)
    arguments = {"sheet": "Scene", "output_folder": str(tmp_path)}
    unfinished = False
    for _ in range(100):
        result = spotting.export_timeline(**arguments)
        if result["finished"]:
            break
        arguments = result["continue_with"]
        if "folder" in result:
            unfinished = (Path(result["folder"]) / spotting.MARKER).is_file()
    assert result["finished"] and unfinished
    folder, original = Path(result["folder"]), Path(whole["folder"])
    assert sorted(p.name for p in tmp_path.glob("Scene v*")) == ["Scene v01", "Scene v02"]
    files = sorted(p.relative_to(folder) for p in folder.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(original) for p in original.rglob("*") if p.is_file())
    for name in files:
        if name.suffix == ".wav":
            np.testing.assert_array_equal(
                soundfile.read(folder / name)[0], soundfile.read(original / name)[0]
            )


def test_time_rules_are_enforced_when_editing(clips):
    with pytest.raises(TelescopeError, match="frame_rate"):
        cuesheet.edit("New", cuesheet.Settings(timeline_start="01:00:00:00"))
    with pytest.raises(TelescopeError, match="before the timeline starts"):
        sheet([{"cue": "1", "at": "00:00:01;00"}])
    with pytest.raises(TelescopeError, match="ambience"):
        sheet([{"cue": "1", "at": "01:00:01;00", "track": "ambience"}])
    result = sheet([{"cue": "007", "at": "01:00:01"}])
    assert result["cues"][0]["cue"] == "7"
    assert any("accurate to the second" in w for w in result["warnings"])
    # Changing how times are read keeps the cue where it was.
    result = cuesheet.edit("Scene", cuesheet.Settings(time_format="clock"))
    assert result["cues"][0]["at"] == "00:00:01.001"
    assert cuesheet.edit()["sheets"] == [{"sheet": "Scene", "cues": 1, "frame_rate": "29.97"}]
    assert json.dumps(result)
