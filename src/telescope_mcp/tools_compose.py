"""The tools that make a new sound out of existing ones."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from . import audio, compose
from .app import CREATE, OutputFolder, OutputName, Sound, tool


@tool(CREATE)
def layer_sounds(
    layers: Annotated[
        list[compose.Layer],
        Field(
            min_length=2,
            max_length=compose.MAX_LAYERS,
            description="The sounds to play together. 'at' and 'align' place each one in time.",
        ),
    ],
    output_name: OutputName = None,
    output_folder: OutputFolder = None,
) -> dict[str, Any]:
    """Mix 2 to 12 sounds into one new file, such as a boom under an impact with a whoosh before it.

    Designed sounds rarely peak at their start. To make two hits land together, give both layers
    the same 'at' and set align to peak. To end a whoosh where an impact hits, set the whoosh's
    align to peak or end and the impact's to peak, with the same 'at'. The result lists where each
    layer starts, peaks and ends, so you can adjust and run it again. A mix that's too loud is
    turned down as a whole, and the result says by how much. Check the result with listen_to_sound
    if you take audio input.
    """
    return compose.layer_sounds(layers, output_name, output_folder)


@tool(CREATE)
def build_sequence(
    sounds: Annotated[
        list[int | str],
        Field(
            min_length=1,
            max_length=compose.MAX_POOL,
            description="The takes to use, each one single hit: sound ids or paths of files this "
            "server made. Numbered takes of one sound work best.",
        ),
    ],
    duration: Annotated[
        float | None,
        Field(gt=0, le=audio.MAX_EDIT_SECONDS, description="Seconds in which hits start."),
    ] = None,
    count: Annotated[int | None, Field(ge=1, le=compose.MAX_HITS)] = None,
    rate: Annotated[compose.Rate | None, Field(description="Hits per rate_unit.")] = None,
    end_rate: Annotated[
        compose.Rate | None,
        Field(
            description="Rate at the end, changing steadily from rate. Lower it to slow down, such "
            "as 110 to 20 per minute for someone coming to a stop."
        ),
    ] = None,
    rate_unit: Literal["per_second", "per_minute"] = "per_minute",
    humanize: Annotated[
        float,
        Field(ge=0, le=1, description="Natural unevenness in timing and level. 0 is exact."),
    ] = 0.3,
    vary: Annotated[
        compose.Vary,
        Field(description="Also alter pitch and tone between repeats. Helps with a small pool."),
    ] = "off",
    movement: Annotated[
        compose.Movement,
        Field(description="alternate swaps left and right, like two feet. The others travel."),
    ] = "none",
    width: Annotated[
        float, Field(ge=0, le=1, description="How far to each side movement goes.")
    ] = 0.5,
    seed: Annotated[
        int | None, Field(ge=0, description="Repeat a seed to get the same file again.")
    ] = None,
    output_name: OutputName = None,
    output_folder: OutputFolder = None,
) -> dict[str, Any]:
    """Place single hits over time: footsteps, gunshots, ticks, knocks or a drum-like pattern.

    Give a rate with duration or count, or give duration and count for even spacing. Takes are
    shuffled and none plays twice in a row. Each hit is timed by its attack, and tails overlap
    without being cut, so the file can run past duration. Use fit_to_length to make it exact. The
    result lists the time and sound of every hit. Check the result with listen_to_sound
    if you take audio input.
    """
    return compose.build_sequence(
        sounds,
        duration=duration,
        count=count,
        rate=rate,
        end_rate=end_rate,
        rate_unit=rate_unit,
        humanize=humanize,
        vary=vary,
        movement=movement,
        width=width,
        seed=seed,
        output_name=output_name,
        output_folder=output_folder,
    )


@tool(CREATE)
def fit_to_length(
    sound: Sound,
    seconds: Annotated[float, Field(gt=0, le=audio.MAX_EDIT_SECONDS)],
    method: Annotated[
        compose.Method,
        Field(
            description="stretch keeps the pitch, from half to twice the length, up to 60 s. loop "
            "extends an ambience with hidden joins. trim cuts with a fade. pad adds silence. auto "
            "picks one and says why."
        ),
    ] = "auto",
    keep: Annotated[
        compose.Keep,
        Field(
            description="For trim and pad: which end of the sound to keep. Use end for risers, so "
            "the hit survives. peak keeps the lead up to the loudest moment. auto picks whichever "
            "still holds the loudest moment."
        ),
    ] = "auto",
    fade_seconds: Annotated[float | None, Field(ge=0, description="Fade for trim.")] = None,
    seamless_loop: Annotated[
        bool, Field(description="Make the end flow into the start, for a game or video loop.")
    ] = False,
    crossfade_seconds: Annotated[
        float | None, Field(ge=0.05, le=5, description="Length of each loop join.")
    ] = None,
    start: Annotated[float, Field(ge=0, description="Use the source from here.")] = 0,
    end: Annotated[float | None, Field(ge=0, description="Use the source up to here.")] = None,
    output_name: OutputName = None,
    output_folder: OutputFolder = None,
) -> dict[str, Any]:
    """Make a sound exactly the number of seconds asked for, as a new file.

    Check the result with listen_to_sound if you take audio input.
    """
    return compose.fit_to_length(
        sound,
        seconds,
        method=method,
        keep=keep,
        fade_seconds=fade_seconds,
        seamless_loop=seamless_loop,
        crossfade_seconds=crossfade_seconds,
        start=start,
        end=end,
        output_name=output_name,
        output_folder=output_folder,
    )
