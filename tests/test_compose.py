from itertools import pairwise

import numpy as np
import pytest
from conftest import RATE, read_wav, tone, write_wav

from telescope_mcp import TelescopeError, compose, library


def burst(lead, seconds=0.3, level=0.5, channels=2, seed=1):
    """Silence, then a hit with a sharp attack and a fast decay."""
    body = np.random.default_rng(seed).uniform(-1, 1, round(seconds * RATE))
    body = (body * np.exp(-np.arange(body.size) / (0.04 * RATE)) * level).astype(np.float32)
    return np.tile(np.pad(body, (round(lead * RATE), 0)), (channels, 1))


@pytest.fixture
def pool(tmp_path):
    root = tmp_path / "Pool"
    made = {
        "early": burst(0.01, seed=1),
        "late": burst(0.12, seed=2),
        "mono": burst(0.05, channels=1, seed=3),
        "rain": np.random.default_rng(4).normal(0, 0.05, (2, 12 * RATE)).astype(np.float32),
        "riser": tone(2) * np.linspace(0, 1, 2 * RATE, dtype=np.float32) ** 2,
        "one": tone(0.5, level=0.2),
        "two": tone(0.5, frequency=700, level=0.3),
        "loud": tone(0.5, level=0.9),
    }
    for name, data in made.items():
        write_wav(root / f"{name}.wav", data)
    library.index_library(str(root))
    return {name: str(root.resolve() / f"{name}.wav") for name in made}


def layer(sound, **options):
    return compose.Layer(sound=sound, **options)


def test_layers_at_unity_are_the_sum_of_the_inputs(pool):
    result = compose.layer_sounds([layer(pool["one"]), layer(pool["two"])])
    mixed, _ = read_wav(result["path"])
    wanted = read_wav(pool["one"])[0] + read_wav(pool["two"])[0]
    assert np.abs(mixed - wanted).max() <= 2 / 2**23


def test_peaks_line_up_even_when_a_layer_must_start_early(pool):
    result = compose.layer_sounds(
        [layer(pool["early"], at=0.05, align="peak"), layer(pool["late"], at=0.05, align="peak")]
    )
    first, second = result["layers"]
    assert abs(first["peaks_at"] - second["peaks_at"]) <= 0.005
    assert second["starts_at"] == 0
    assert result["shifted_by_seconds"] > 0


def test_a_loud_mix_is_lowered_as_a_whole(pool):
    result = compose.layer_sounds([layer(pool["loud"]), layer(pool["loud"], gain_db=-6)])
    assert result["lowered_by_db"] == pytest.approx(20 * np.log10(0.9 * (1 + 10**-0.3)) + 0.1, 0.05)
    assert result["peak_db"] == -0.1
    mixed, _ = read_wav(result["path"])
    ratio = mixed[0, 100] / read_wav(pool["loud"])[0][0, 100]
    assert ratio == pytest.approx((1 + 10**-0.3) * 10 ** (-result["lowered_by_db"] / 20), 0.01)


def test_mono_and_other_rates_are_combined(pool, tmp_path):
    result = compose.layer_sounds(
        [layer(pool["mono"]), layer(pool["one"], operations=[{"type": "reverse"}], pan=-1)]
    )
    mixed, rate = read_wav(result["path"])
    assert mixed.shape[0] == 2 and rate == RATE and not np.array_equal(mixed[0], mixed[1])


def test_a_bad_layer_is_named(pool):
    with pytest.raises(TelescopeError, match="Layer 2"):
        compose.layer_sounds([layer(pool["one"]), layer(999)])
    trim = {"type": "trim", "start": 5}
    with pytest.raises(TelescopeError, match="Layer 2.*empty"):
        compose.layer_sounds([layer(pool["one"]), layer(pool["two"], operations=[trim])])


def test_hits_land_on_schedule_despite_different_lead_ins(pool):
    takes = [pool["early"], pool["late"], pool["mono"]]
    result = compose.build_sequence(takes, count=9, rate=90, humanize=0)
    mixed, rate = read_wav(result["path"])
    times = [hit["at"] for hit in result["hits"]]
    assert np.allclose(np.diff(times), 60 / 90, atol=0.001)
    for hit in result["hits"]:
        first = round((hit["at"] - 0.05) * rate) if hit["at"] > 0.05 else 0
        heard = first + np.argmax(np.abs(mixed[0, first:]) > 0.1)
        assert abs(heard / rate - hit["at"]) <= 0.002
    used = [hit["sound"] for hit in result["hits"]]
    assert all(a != b for a, b in pairwise(used))
    assert all(sorted(used[i : i + 3]) == sorted(takes) for i in (0, 3, 6))


def test_a_seed_repeats_the_same_file(pool):
    options = {"duration": 3, "rate": 4, "rate_unit": "per_second", "end_rate": 1}
    options |= {"vary": "subtle", "seed": 5}
    takes = [pool["early"], pool["late"]]
    first = compose.build_sequence(takes, movement="alternate", **options)
    second = compose.build_sequence(takes, movement="alternate", **options)
    assert read_wav(first["path"])[0].tobytes() == read_wav(second["path"])[0].tobytes()
    gaps = np.diff([hit["at"] for hit in first["hits"]])
    assert gaps[-1] > 2 * gaps[0]  # slowing down


def test_schedule_and_pool_errors(pool):
    with pytest.raises(TelescopeError, match="only one"):
        compose.build_sequence([pool["early"]], rate=60, count=2, duration=2)
    with pytest.raises(TelescopeError, match="Sound 2"):
        compose.build_sequence([pool["early"], 999], count=2, duration=2)


@pytest.mark.parametrize(
    "sound, seconds, method",
    [
        ("rain", 40.5, "loop"),
        ("rain", 11.0, "stretch"),
        ("rain", 3.0, "trim"),
        ("one", 0.7, "stretch"),
        ("one", 5.0, "pad"),
    ],
)
def test_fit_is_exact_and_picks_a_sensible_method(pool, sound, seconds, method):
    result = compose.fit_to_length(pool[sound], seconds)
    assert result["method"] == method and result["why"]
    assert read_wav(result["path"])[0].shape[1] == round(seconds * RATE)


@pytest.mark.parametrize("seconds", [5.0, 31.0])
def test_a_seamless_loop_holds_its_level_at_every_join(pool, seconds):
    result = compose.fit_to_length(pool["rain"], seconds, method="loop", seamless_loop=True)
    mixed, rate = read_wav(result["path"])
    twice = np.concatenate([mixed, mixed], axis=1)
    fade = round(result["crossfade_seconds"] * rate)
    starts = [round(join["at"] * rate) for join in result["joins"]] + [mixed.shape[1]]
    for start in starts:
        level = [
            10 * np.log10(np.mean(twice[:, begin : begin + fade] ** 2))
            for begin in (start - fade, start, start + fade)
        ]
        assert abs(level[1] - (level[0] + level[2]) / 2) < 1.5
    assert np.abs(mixed[:, 0] - mixed[:, -1]).max() <= np.abs(np.diff(mixed)).max()


def test_trimming_a_riser_keeps_its_end(pool):
    result = compose.fit_to_length(pool["riser"], 0.5)
    assert result["kept"] == "end"
    assert read_wav(result["path"])[0][:, -1000:].max() > 0.2


def test_trimming_keeps_a_hit_from_the_middle(pool, tmp_path):
    hit = np.concatenate([tone(2, level=0.02), burst(0, seconds=2)], axis=1)
    write_wav(tmp_path / "Middle" / "hit.wav", hit)
    library.index_library(str(tmp_path / "Middle"))
    result = compose.fit_to_length(str((tmp_path / "Middle" / "hit.wav").resolve()), 1.0)
    assert result["kept"] == "peak"
    assert np.abs(read_wav(result["path"])[0]).max() > 0.3


def test_stretch_has_a_limit(pool):
    with pytest.raises(TelescopeError, match="Use loop, trim or pad"):
        compose.fit_to_length(pool["one"], 5, method="stretch")


def test_very_long_layers_are_refused(pool, monkeypatch):
    monkeypatch.setattr(compose, "MAX_LAYER_SECONDS", 5)
    with pytest.raises(TelescopeError, match="add up to"):
        compose.layer_sounds([layer(pool["rain"]), layer(pool["one"])])
    trim = [{"type": "trim", "end": 1}]
    compose.layer_sounds([layer(pool["rain"], operations=trim), layer(pool["one"])])
