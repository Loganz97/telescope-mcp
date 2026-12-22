"""use_telescope_tools: Telescope's own effects, run by the Telescope app. Registered on Windows only."""

from __future__ import annotations

import sys
from typing import Annotated, Any

from pydantic import Field

from . import native
from .app import CREATE, OutputFolder, OutputName, Sound, tool


def _driver() -> native.Driver:
    from . import native_win

    return native_win.Driver()


def use_telescope_tools(
    sound: Sound,
    steps: Annotated[
        list[native.NativeStep],
        Field(
            description="Telescope's tools to run, in order, up to 4. Fades and Normalize work on "
            "the whole sound. Distance and Variation take the same settings as their panels in "
            "the app.",
            min_length=1,
            max_length=native.MAX_STEPS,
        ),
    ],
    output_name: OutputName = None,
    output_folder: OutputFolder = None,
) -> dict[str, Any]:
    """Run Telescope's own Distance, Variation, Normalize, Fade In, Fade Out or Reverse on a sound,
    so the result is exactly what the Telescope app makes. The app runs out of sight, on its own
    settings, and never touches the user's Telescope, library or original files. Each call takes
    about 7 to 18 s per Distance or Variation step. Every result is checked before it's returned;
    if anything goes wrong, nothing is returned and the error says so."""
    return native.run_steps(sound, steps, output_name, output_folder, _driver)


if sys.platform == "win32":
    tool(CREATE)(use_telescope_tools)
