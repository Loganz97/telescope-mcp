import csv
import json
from pathlib import Path

import anyio
import numpy as np
import pytest
import soundfile
from conftest import RATE, tone, write_wav
from mcp import Client
from scipy import signal

from telescope_mcp import TelescopeError, audio, dsp, export, library
from telescope_mcp.server import mcp


def items(*sounds, **named):
    return [export.ExportItem(sound=sound, **named) for sound in sounds]


def ids(root):
    return [r["id"] for r in library.search(group_takes=False, limit=100)["results"]]


@pytest.mark.parametrize("new_rate, edge", [(48000, 20000), (44100, 18000)])
def test_rate_conversion_is_flat_and_does_not_alias(new_rate, edge):
    ratio = np.array([new_rate, 96000]) // np.gcd(new_rate, 96000)
    taps = dsp.rate_filter(*ratio)
    frequencies, response = signal.freqz(taps, worN=1 << 20, fs=96000 * ratio[0])
    level = 20 * np.log10(np.abs(response) + 1e-12)
    assert np.abs(level[frequencies <= edge]).max() < 0.1
    assert level[frequencies >= new_rate - 20000].max() < -90


def test_blocks_give_the_same_result_as_the_whole_sound():
    random = np.random.default_rng(1)
    sound = (random.standard_normal((2, 250_000)) * 0.1).astype(np.float32)
    taps = dsp.rate_filter(147, 320)
    whole = signal.resample_poly(sound, 147, 320, axis=1, window=taps)
    for size in (999, 70_000):
        blocks = (sound[:, i : i + size] for i in range(0, sound.shape[1], size))
        joined = np.concatenate(list(dsp.convert_rate(blocks, 96000, 44100)), axis=1)
        assert joined.shape == whole.shape
        assert np.abs(joined - whole).max() < 1e-6


def test_copy_is_byte_for_byte_and_conversion_keeps_tags(sounds, tmp_path):
    boom = next(sounds.rglob("DSGNBoom*.wav"))
    copied = export.export(items(str(boom)), subfolder="scene 1")["results"][0]
    assert copied["copied_unchanged"]
    assert Path(copied["path"]).read_bytes() == boom.read_bytes()
    made = export.export(
        items(str(boom)), sample_rate=44100, bit_depth=16, channels="mono",
        name_pattern="s1_{number}_{title}_{category}",
    )["results"][0]  # fmt: skip
    info = soundfile.info(made["path"])
    assert (info.samplerate, info.subtype, info.channels) == (44100, "PCM_16", 1)
    assert made["path"].endswith("s1_01_Abyss_DESIGNED.wav")
    assert library.read_info(library.resolve(made["path"])).keywords.startswith("Deep, Boom")


def test_bad_items_and_names_stay_inside_the_folder(sounds, tmp_path):
    first, second = ids(sounds)[:2]
    target = tmp_path / "project"
    target.mkdir()
    result = export.export(
        [
            export.ExportItem(sound=first, name="../../escape"),
            export.ExportItem(sound=999),
            export.ExportItem(sound=second, name=".."),
            export.ExportItem(sound=second, name="fine"),
        ],
        output_folder=str(target),
    )
    assert (result["exported"], result["failed"]) == (2, 2)
    assert {p.parent for p in tmp_path.rglob("*escape*")} == {target}
    for subfolder in ("..", "a/b", "C:\\x"):
        with pytest.raises(TelescopeError):
            export.export(items(first), output_folder=str(target), subfolder=subfolder)
    with pytest.raises(TelescopeError):
        export.export(items(first), name_pattern="{number.__class__}")


def test_loudness_matching_reports_what_the_ceiling_held_back(tmp_path):
    click = np.zeros((2, RATE), np.float32)
    click[:, 100:120] = 0.8
    root = tmp_path / "In"
    levels = {"soft": tone(level=0.02), "loud": tone(level=0.5), "click": click}
    for name, sound in levels.items():
        write_wav(root / f"{name}.wav", sound)
    library.index_library(str(root))
    result = export.export(
        [export.ExportItem(sound=str((root / f"{n}.wav").resolve())) for n in levels],
        match_loudness=export.MatchLoudness(target_lufs=-20),
    )
    soft, loud, held = result["results"]
    for made in (soft, loud):
        assert audio.analyze(made["path"])["loudness_lufs"] == pytest.approx(-20, abs=0.1)
    assert held["short_by_lu"] > 1
    assert audio.analyze(held["path"])["peak_db"] == pytest.approx(-1, abs=0.1)


def test_median_and_like_targets(sounds):
    chosen = ids(sounds)
    result = export.export(items(*chosen), match_loudness=export.MatchLoudness())
    assert result["failed"] == 0
    for item in result["results"]:
        lufs = audio.analyze(item["path"])["loudness_lufs"]
        assert lufs == pytest.approx(result["target_lufs"], abs=0.2)
    like = export.export(items(chosen[1]), match_loudness=export.MatchLoudness(like=chosen[0]))
    assert like["target_lufs"] == pytest.approx(audio.analyze(chosen[0])["loudness_lufs"], abs=0.1)


def test_continuing_finishes_without_duplicates(sounds, monkeypatch, tmp_path):
    monkeypatch.setattr(export, "TIME_BUDGET", 0)
    chosen = ids(sounds)
    arguments = {
        "sounds": [{"sound": i} for i in chosen],
        "subfolder": "batch",
        "name_pattern": "take_{number}",
        "write_list": True,
        "bit_depth": 16,
        "match_loudness": {},
    }

    async def until_done(arguments):
        async with Client(mcp) as client:
            for _ in range(20):
                reply = await client.call_tool("export_sounds", arguments)
                assert not reply.is_error, reply.content
                arguments = json.loads(reply.content[0].text).get("continue_with")
                if not arguments:
                    return
        raise AssertionError("The export never finished.")

    anyio.run(until_done, arguments)
    folder = tmp_path / "exports" / "batch"
    assert sorted(p.name for p in folder.glob("*.wav")) == [
        f"take_{n:02d}.wav" for n in range(1, len(chosen) + 1)
    ]
    assert [p.name for p in folder.glob("*.csv")] == ["export list.csv"]
    with open(folder / "export list.csv", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert [r["file"] for r in rows] == [f"take_{n:02d}.wav" for n in range(1, len(chosen) + 1)]


def test_operations_apply_to_each_sound_and_failures_are_per_item(sounds):
    chosen = ids(sounds)
    trim = audio.Trim(type="trim", start=0.5)
    result = export.export(items(*chosen), operations=[trim])
    # The footsteps are only 0.3 s long, so the trim can't apply to them.
    assert (result["exported"], result["failed"]) == (2, 3)
