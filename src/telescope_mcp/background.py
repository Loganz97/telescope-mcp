"""Keeps search by sound up to date in a separate, low-priority process.

Nothing here does anything until the user has set up the model. After that, a process starts when
the server starts, when index_library finds new sounds and when setup finishes. It measures what's
waiting and ends. A lock on a file lets only one work at a time, whichever assistant started it, and
the system drops that lock if the process dies. Every finished sound is saved, so the next process
goes on from there.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, BinaryIO, NamedTuple

from . import TelescopeError, config, library, sound_model, vectors

LOCK_WAIT_SECONDS = 5.0
STOP_WAIT_SECONDS = 60.0
BUSY = """\
Another process is already measuring sounds, usually the background one. To do it here instead, run
these two commands, and run the first one with --resume when you're done:
  telescope-mcp index-by-sound --pause
  telescope-mcp index-by-sound"""

_started: subprocess.Popen | None = None


# The user's choices, in sound.json


class Settings(NamedTuple):
    automatic: bool = True
    only: tuple[str, ...] = ()  # parts of library or folder names, or empty for everything


def settings() -> Settings:
    try:
        saved = json.loads((config.data_dir() / "sound.json").read_text("utf-8"))
        return Settings(bool(saved["automatic"]), tuple(map(str, saved["only"])))
    except FileNotFoundError:
        return Settings()
    except (OSError, ValueError, KeyError, TypeError):
        # Don't measure sounds that the user may have left out.
        return Settings(automatic=False)


def change(automatic: bool | None = None, only: list[str] | None = None) -> Settings:
    old = settings()
    new = Settings(
        old.automatic if automatic is None else automatic,
        old.only if only is None else tuple(filter(None, (name.strip() for name in only))),
    )
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    part = home / f"sound.json.{os.getpid()}.part"
    part.write_text(json.dumps(new._asdict()), "utf-8")
    part.replace(home / "sound.json")
    return new


# One at a time


def _take(file: BinaryIO) -> None:
    """Lock a file or raise OSError. The system lets go of it when the process ends."""
    if sys.platform == "win32":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _give_back(file: BinaryIO) -> None:
    if sys.platform == "win32":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_UN)


@contextmanager
def alone(wait: float = 0) -> Iterator[bool]:
    """Whether this process may measure sounds. False when another one still is after the wait."""
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait
    with open(home / "sound.lock", "ab") as file:
        while True:
            try:
                _take(file)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(0.2)
        try:
            yield True
        finally:
            _give_back(file)


# Starting it


def start(rescan: bool = False) -> bool:
    """Start the background process if there's work for it. Returns at once."""
    global _started
    if not sound_model.ready():
        return False
    chosen = settings()
    if not chosen.automatic or not (rescan or _work(chosen)):
        return False
    # If one is running, the new one waits a moment for it and then leaves the rest to it. Checking
    # here instead could miss sounds that were added just as the running one finished.
    command = [sys.executable, "-P", "-m", "telescope_mcp.background"]
    options: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "cwd": config.data_dir(),
        "env": {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    }
    if rescan:
        command.append("--rescan")
    if _started:
        _started.poll()  # clears away one that has ended
    tries: list[dict[str, Any]] = [{"start_new_session": True}]
    if sys.platform == "win32":
        flags = (
            subprocess.CREATE_NO_WINDOW
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )
        # An assistant may end everything it started when it closes. The first try asks to be left
        # out of that, which isn't always allowed.
        away = flags | subprocess.CREATE_BREAKAWAY_FROM_JOB
        tries = [{"creationflags": away}, {"creationflags": flags}]
    for extra in tries:
        try:
            _started = subprocess.Popen(command, **extra, **options)
            return True
        except OSError as error:
            problem = error
    _report(problem)
    return False


def start_with_server() -> None:
    """Pick up where the last chat stopped, and look for added or removed files."""
    try:
        start(rescan=True)
    except Exception as error:  # noqa: BLE001 - the server must run whatever happens here
        _report(error)


def stop() -> None:
    """End the background process and wait until it has."""
    change(automatic=False)
    with alone(wait=STOP_WAIT_SECONDS) as stopped:
        if not stopped:
            raise TelescopeError("Sounds are still being measured. Try again in a minute.")


# What the process does


def _work(chosen: Settings) -> bool:
    return bool(vectors.waiting(only=chosen.only) or vectors.texts_waiting(only=chosen.only))


def _report(error: Exception | None) -> None:
    """Keep the last problem where status() can show it, since nobody sees this process."""
    file = config.data_dir() / "sound-problem.txt"
    try:
        if error is None:
            file.unlink(missing_ok=True)
        else:
            file.write_text(f"{error or type(error).__name__}", "utf-8")
    except OSError:
        pass


def run(rescan: bool = False) -> None:
    """Measure what's waiting, then end. Prints nothing."""
    if hasattr(os, "nice"):
        os.nice(10)
    try:
        with alone(wait=LOCK_WAIT_SECONDS) as mine:
            if not mine:
                return
            _report(None)
            if rescan:
                library.rescan_if_changed()
            while (chosen := settings()).automatic and sound_model.ready():
                if _work(chosen):
                    vectors.index(only=chosen.only, keep_going=lambda now=chosen: settings() == now)
                if settings() == chosen:
                    return
    except Exception as error:  # noqa: BLE001 - reported to the user through status()
        _report(error)


# What the user sees


def status() -> dict[str, Any] | None:
    """Progress, or None when search by sound isn't set up."""
    if not sound_model.ready():
        return None
    chosen = settings()
    waiting = vectors.waiting(only=chosen.only)
    running = _started is not None and _started.poll() is None  # it may still be starting up
    if not running:
        with alone() as free:
            running = not free
    result: dict[str, Any] = {
        "state": "measuring in the background"
        if running
        else "paused"
        if not chosen.automatic
        else "waiting for the next start"
        if waiting
        else "up to date",
        "measured": len(vectors.load_vectors()[0]),
        "waiting": len(waiting),
    }
    if waiting:
        result["minutes_left"] = vectors.minutes(waiting)
    if chosen.only:
        result["only"] = list(chosen.only)
    try:
        result["problem"] = (config.data_dir() / "sound-problem.txt").read_text("utf-8")
    except OSError:
        pass
    return result


def after_indexing(result: dict[str, Any]) -> dict[str, Any]:
    """Follow a scan by measuring what's new, or offer search by sound with a first library."""
    if sound_model.ready():
        started = start()
        if started and (progress := status()):
            result["search_by_sound"] = {
                **progress,
                "state": "measuring in the background",
                "note": "If new sounds have a license that doesn't allow using them with AI, call "
                "index_by_sound with action pause.",
            }
    elif any(scan["added"] for scan in result["scanned"]):
        with library.connect() as db:
            counts = dict(db.execute("SELECT root, count(*) FROM sounds GROUP BY root").fetchall())
            rows = db.execute("SELECT * FROM sounds").fetchall()
        if any(scan["added"] == counts.get(scan["folder"]) for scan in result["scanned"]):
            result["optional_next_step"] = sound_model.offer(vectors.minutes(rows))
    return result


if __name__ == "__main__":
    run(rescan="--rescan" in sys.argv)
