"""Build the README's demo scene, using sounds made entirely by this script.

It makes a small tagged library, then calls the same tools an assistant would: search, edit, layer,
sequence and timeline. Nothing here is a recording, so you're free to use the results. Run it with

    uv run python examples/rainy_night.py "path/to/a/new/folder"
"""

import json
import os
import struct
import sys
from pathlib import Path

import anyio
import numpy as np
import soundfile
from scipy import signal

RATE = 48000
random = np.random.default_rng(12)


def seconds(length):
    return np.arange(round(length * RATE)) / RATE


def noise(length, low, high, order=2):
    raw = random.normal(size=round(length * RATE))
    band = signal.butter(order, (low, high), "bandpass", fs=RATE, output="sos")
    out = signal.sosfilt(band, raw)
    return out / np.std(out)


def ring(length, modes):
    """A struck object: each mode is a frequency in Hz, a level and a decay in seconds."""
    time = seconds(length)
    return sum(
        level * np.exp(-time / decay) * np.sin(2 * np.pi * frequency * time)
        for frequency, level, decay in modes
    )


def add(out, part, at):
    start = round(at * RATE)
    end = min(len(out), start + len(part))
    out[start:end] += part[: end - start]


def finish(sound, peak=0.7, fade=0.02):
    """Match the level, soften the very end and return stereo."""
    sound = np.atleast_2d(sound)
    sound = np.repeat(sound, 2, axis=0) if len(sound) == 1 else sound
    sound = signal.sosfilt(signal.butter(2, 25, "highpass", fs=RATE, output="sos"), sound)
    count = round(fade * RATE)
    sound[:, -count:] *= np.cos(np.linspace(0, np.pi / 2, count))
    return peak * sound / np.abs(sound).max()


def rain():
    length = 14
    sides = []
    shared = noise(length, 500, 9000, 1)
    for _ in range(2):
        out = 0.5 * shared + 0.8 * noise(length, 900, 11000, 1) + 0.35 * noise(length, 120, 500, 1)
        for at in random.uniform(0, length - 0.1, 900):  # single drops close to the listener
            pitch = random.uniform(1800, 6500)
            add(out, random.exponential(1.3) * ring(0.03, [(pitch, 1, 0.004)]), at)
        sides.append(out)
    return finish(np.array(sides), 0.5)


def thunder():
    length = 9
    time = seconds(length)
    rolls = np.zeros_like(time)
    for at, level, rise, fall in (
        (0.15, 1, 0.04, 0.7), (0.8, 0.75, 0.15, 1.0), (1.9, 0.6, 0.3, 1.3), (3.4, 0.35, 0.4, 1.8),
    ):  # fmt: skip
        after = np.maximum(time - at, 0)
        rolls += level * (1 - np.exp(-after / rise)) * np.exp(-after / fall)
    sides = []
    shared = noise(length, 28, 110)
    for _ in range(2):
        rumble = shared + 0.5 * noise(length, 60, 260) + 0.12 * noise(length, 200, 900, 1)
        wobble = 1 + 0.35 * noise(length, 1, 7, 1)
        sides.append(rumble * rolls * np.clip(wobble, 0.1, 2))
    return finish(np.tanh(0.5 * np.array(sides)), 0.8, 1)


def step():
    """A hard shoe on boards: the heel, then a lighter sole."""
    out = np.zeros(round(0.45 * RATE))
    for at, level, bright in ((0.004, 1, 1), (0.004 + random.uniform(0.07, 0.1), 0.35, 1.5)):
        body = random.uniform(0.92, 1.08)
        modes = [(95, 1, 0.04), (190, 0.7, 0.025), (430, 0.35, 0.014), (1150 * bright, 0.2, 0.006)]
        add(out, level * ring(0.3, [(f * body, a, d) for f, a, d in modes]), at)
        click = noise(0.05, 900, 7000, 1) * np.exp(-seconds(0.05) / 0.005)
        add(out, 0.16 * level * bright * click, at)
        scuff = noise(0.12, 1500, 6000, 1) * np.hanning(round(0.12 * RATE))
        add(out, 0.012 * level * scuff, at)
    return finish(out)


def knock():
    """Knuckles on a heavy wooden door."""
    body = random.uniform(0.96, 1.04)
    modes = [
        (118, 0.8, 0.09),
        (205, 1, 0.06),
        (345, 0.6, 0.04),
        (610, 0.35, 0.02),
        (980, 0.2, 0.01),
    ]
    out = np.zeros(round(0.6 * RATE))
    add(out, ring(0.55, [(f * body, a, d) for f, a, d in modes]), 0.004)
    add(out, 0.12 * noise(0.03, 700, 5000, 1) * np.exp(-seconds(0.03) / 0.003), 0.004)
    return finish(out)


def creak():
    """A dry hinge: it sticks and slips many times a second, and the door rings with each slip."""
    length = 3.2
    out = np.zeros(round(length * RATE))
    at = 0.1
    while at < length - 0.3:
        place = at / length
        speed = 38 + 85 * np.sin(np.pi * place) ** 2 + 14 * np.sin(9 * place)
        level = np.sin(np.pi * place) ** 0.6 * random.uniform(0.6, 1)
        bend = 1 + 0.18 * np.sin(np.pi * place)
        modes = [(420, 0.5, 0.012), (870, 1, 0.01), (1540, 0.7, 0.007), (2650, 0.35, 0.004)]
        add(out, level * ring(0.08, [(f * bend, a, d) for f, a, d in modes]), at)
        at += random.uniform(0.88, 1.12) / speed
    return finish(out, 0.6, 0.2)


def whoosh():
    """Air rushing past: a band of noise that rises in pitch and level, then drops away."""
    time = seconds(1.8)
    level = np.where(time < 1.4, (time / 1.4) ** 3, np.exp(-(time - 1.4) / 0.09))
    sides = []
    for _ in range(2):
        out = np.zeros_like(time)
        for centre in np.geomspace(250, 6000, 14):
            sweep = 300 * (18 ** np.clip(time / 1.4, 0, 1))
            weight = np.exp(-(np.log2(centre / sweep) ** 2) / 0.6)
            out += weight * noise(1.8, centre * 0.8, centre * 1.25)
        sides.append(out * level)
    return finish(np.array(sides))


def impact():
    """A struck steel plate."""
    out = np.zeros(round(3.5 * RATE))
    plate = [(180, 1), (412, 0.7), (733, 0.5), (1168, 0.4), (1720, 0.28), (2466, 0.2), (3390, 0.12)]
    modes = [(f * random.uniform(0.99, 1.01), a, 0.9 * (180 / f) ** 0.5) for f, a in plate]
    modes += [(f * 1.006, a * 0.6, d) for f, a, d in modes]  # close pairs shimmer
    add(out, ring(3.4, modes), 0.01)
    add(out, 0.9 * noise(0.3, 80, 6000, 1) * np.exp(-seconds(0.3) / 0.03), 0.01)
    return finish(np.tanh(0.8 * out), 0.8, 0.5)


def boom():
    """A falling sub tone with a soft, low rumble under it."""
    time = seconds(5)
    pitch = 38 + 55 * np.exp(-time / 0.12)
    tone = np.tanh(1.8 * np.sin(2 * np.pi * np.cumsum(pitch) / RATE))
    level = np.minimum(time / 0.012, 1) * np.exp(-time / 1.1)
    return finish((tone + 0.35 * noise(5, 35, 160)) * level, 0.8, 1)


def write(folder, name, sound, **tags):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.wav"
    soundfile.write(path, sound.T, RATE, "PCM_24")
    body = "".join(f"<{key.upper()}>{value}</{key.upper()}>" for key, value in tags.items())
    raw = f"<BWFXML><USER>{body}</USER></BWFXML>".encode()
    with open(path, "r+b") as file:
        file.seek(0, 2)
        file.write(struct.pack("<4sI", b"iXML", len(raw)) + raw + b"\0" * (len(raw) & 1))
        size = file.tell() - 8
        file.seek(4)
        file.write(struct.pack("<I", size))


def make_library(root):
    def one(folder, name, sound, keywords):
        write(root / folder, name, sound, tracktitle=name, keywords=keywords, library="Rainy Night")

    one("Weather", "Rain Steady Night", rain(), "Rain, Ambience, Night, Weather, Steady")
    one("Weather", "Thunder Rolling", thunder(), "Thunder, Storm, Weather, Rumble")
    for number in range(1, 6):
        one("Footsteps", f"Boots Wood {number:02d}", step(), "Footstep, Boots, Wood, Walk")
    for number in range(1, 4):
        one("Doors", f"Knock Heavy Door {number:02d}", knock(), "Knock, Door, Wood")
    one("Doors", "Creak Old Hinge", creak(), "Door, Creak, Hinge, Open")
    one("Designed", "Whoosh Rising", whoosh(), "Whoosh, Rise, Transition, Air")
    one("Designed", "Impact Steel Plate", impact(), "Impact, Metal, Hit")
    one("Designed", "Boom Deep", boom(), "Boom, Deep, Sub, Low")


async def build(root):
    from mcp import Client

    from telescope_mcp.server import mcp

    async with Client(mcp) as client:

        async def use(name, **options):
            result = await client.call_tool(name, options)
            if result.is_error:
                raise SystemExit(f"{name}: {result.content[0].text}")
            return json.loads(result.content[0].text)

        async def find(query, count=1):
            found = (await use("search_sounds", query=query))["results"]
            sounds = [found[0]["id"]]
            if count > 1:
                takes = (await use("search_sounds", query=query, group_takes=False))["results"]
                sounds = [take["id"] for take in takes[:count]]
            return sounds

        await use("index_library", add_folder=str(root / "Library"))
        (rain_id,), (thunder_id,) = (
            await find("steady rain at night"),
            await find("rolling thunder"),
        )
        (creak_id,) = await find("door creak")
        (whoosh_id,), (impact_id,) = await find("rising whoosh"), await find("metal impact")
        (boom_id,) = await find("deep boom")
        made = str(root / "Made")
        Path(made).mkdir(exist_ok=True)
        walk = await use(
            "build_sequence", sounds=await find("boots walk wood", 5), count=12, rate=105,
            end_rate=45, movement="alternate", width=0.25, seed=4,
            output_name="Boots slow to a stop", output_folder=made,
        )  # fmt: skip
        knocks = await use(
            "build_sequence", sounds=await find("knock door", 3), count=3, rate=150, seed=2,
            output_name="Three knocks", output_folder=made,
        )  # fmt: skip
        hit = await use(
            "layer_sounds",
            layers=[
                {"sound": whoosh_id, "at": 1.75, "align": "peak", "gain_db": -5},
                {"sound": impact_id, "at": 2.0, "align": "peak", "gain_db": -4},
                {"sound": boom_id, "at": 2.0, "align": "peak"},
            ],
            output_name="The reveal", output_folder=made,
        )  # fmt: skip
        cues = [
            {"cue": "1", "at": "01:00:00:00", "until": "01:00:32:00", "sound": rain_id,
             "track": "ambience", "description": "rain", "gain_db": -4, "fade_in": 1.5,
             "fade_out": 3},
            {"cue": "2", "at": "01:00:02:00", "sound": thunder_id, "description": "thunder",
             "gain_db": -6},
            {"cue": "3", "at": "01:00:07:12", "sound": walk["path"], "track": "foley",
             "description": "boots", "gain_db": -3},
            {"cue": "4", "at": "01:00:17:12", "sound": knocks["path"], "track": "foley",
             "description": "knocks", "gain_db": -2},
            {"cue": "5", "at": "01:00:20:00", "sound": creak_id, "track": "foley",
             "description": "door creak", "gain_db": -9},
            {"cue": "6", "at": "01:00:25:12", "sound": hit["path"], "align": "peak",
             "description": "the reveal", "gain_db": -1},
        ]  # fmt: skip
        settings = {
            "frame_rate": "24",
            "timeline_start": "01:00:00:00",
            "timeline_end": "01:00:32:00",
        }
        await use("edit_cue_sheet", sheet="Rainy night", settings=settings, set_cues=cues)
        result = await use("export_timeline", sheet="Rainy night", output_folder=str(root))
        print(json.dumps({"walk": walk, "knocks": knocks, "hit": hit, "scene": result}, indent=1))


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Name a new folder for the sounds and the scene.")
    root = Path(sys.argv[1]).resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} isn't empty. Name a new folder.")
    os.environ["TELESCOPE_MCP_HOME"] = str(root / "Index")  # keeps your own index out of this
    make_library(root / "Library")
    anyio.run(build, root)


if __name__ == "__main__":
    main()
