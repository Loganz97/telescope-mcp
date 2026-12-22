"""Frame rates, timecode labels and clock times. Positions are whole frames and exact fractions."""

from __future__ import annotations

import re
from fractions import Fraction

from . import TelescopeError

RATES = {
    "23.976": Fraction(24000, 1001),
    "24": Fraction(24),
    "25": Fraction(25),
    "29.97": Fraction(30000, 1001),
    "30": Fraction(30),
    "50": Fraction(50),
    "59.94": Fraction(60000, 1001),
    "60": Fraction(60),
}
DROP_RATES = ("29.97", "59.94")

_LABEL = re.compile(r"(\d{1,2}):([0-5]\d):([0-5]\d)(?:([:;])(\d{1,2}))?")
_CLOCK = re.compile(r"(?:(\d{1,2}):)?([0-5]?\d):([0-5]?\d(?:\.\d+)?)")


def _dropped(rate_name: str, drop: bool) -> int:
    """How many frame numbers each minute skips, apart from every tenth minute."""
    return {"29.97": 2, "59.94": 4}[rate_name] if drop else 0


def parse_label(text: str, rate_name: str, drop: bool) -> tuple[int, list[str]]:
    """A timecode label as frames counted from 00:00:00:00, with anything worth telling."""
    match = _LABEL.fullmatch(text.strip())
    if not match or int(match[1]) > 23:
        raise TelescopeError(
            f'"{text}" isn\'t a timecode. Write it as HH:MM:SS:FF, with ; before the frames for '
            "drop-frame."
        )
    hours, minutes, seconds = int(match[1]), int(match[2]), int(match[3])
    nominal = round(RATES[rate_name])
    notes = []
    if match[4] == ";" and not drop:
        raise TelescopeError(
            f'"{text}" is a drop-frame label, but this sheet doesn\'t use drop-frame. If the '
            "picture does, set drop_frame to true."
        )
    if match[4] == ":" and drop:
        notes.append("colon")
    frame = int(match[5] or 0)
    if match[4] is None:
        notes.append("seconds")
    if frame >= nominal:
        raise TelescopeError(
            f'"{text}" has frame {frame}. At {rate_name} fps the last is {nominal - 1}.'
        )
    skipped = _dropped(rate_name, drop)
    if skipped and seconds == 0 and minutes % 10 and frame < skipped:
        notes.append(
            f"Drop-frame has no label {text}, so the next one, "
            f"{hours:02d}:{minutes:02d}:00;{skipped:02d}, was used."
        )
        frame = skipped
    total_minutes = 60 * hours + minutes
    frames = nominal * (60 * total_minutes + seconds) + frame
    return frames - skipped * (total_minutes - total_minutes // 10), notes


def format_label(frames: int, rate_name: str, drop: bool) -> str:
    nominal = round(RATES[rate_name])
    skipped = _dropped(rate_name, drop)
    if skipped:
        per_ten = 600 * nominal - 9 * skipped
        per_minute = 60 * nominal - skipped
        tens, rest = divmod(frames, per_ten)
        frames += 9 * skipped * tens
        if rest >= 60 * nominal:
            frames += skipped * (1 + (rest - 60 * nominal) // per_minute)
    seconds, frame = divmod(frames, nominal)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{';' if drop else ':'}{frame:02d}"


def parse_clock(text: str, rate_name: str) -> tuple[int, list[str]]:
    """A media player's time, such as 12:04.5, as the nearest whole number of frames."""
    match = _CLOCK.fullmatch(text.strip())
    if not match:
        raise TelescopeError(
            f'"{text}" isn\'t a clock time. Write it as HH:MM:SS or MM:SS, with decimals if you '
            "have them. This sheet's time_format is clock."
        )
    seconds = 3600 * int(match[1] or 0) + 60 * int(match[2]) + Fraction(match[3])
    return round(seconds * RATES[rate_name]), [] if "." in text else ["seconds"]


def format_clock(seconds: Fraction) -> str:
    milliseconds = round(seconds * 1000)
    sign, milliseconds = "-" if milliseconds < 0 else "", abs(milliseconds)
    hours, rest = divmod(milliseconds, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    return f"{sign}{hours:02d}:{minutes:02d}:{rest / 1000:06.3f}"


def sample_at(frames: int, rate_name: str, sample_rate: int) -> int:
    """The sample where a frame begins, counted from the start of the timeline.

    It's worked out from zero each time, so rounding never adds up.
    """
    return round(frames * sample_rate / RATES[rate_name])
