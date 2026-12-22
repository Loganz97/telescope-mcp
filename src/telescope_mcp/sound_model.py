"""The optional model behind search by sound: downloading it, checking it and removing it.

The model is a finished one, LAION's larger_clap_general (Apache-2.0), in the smaller ONNX files
published as Xenova/larger_clap_general. Nothing here runs by itself. The user starts the download
with "telescope-mcp setup-sound", which is the only part of this package that uses the network.
"""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from . import TelescopeError, config

REPOSITORY = "Xenova/larger_clap_general"
REVISION = "d78c3994912c441f0151a5cc44d86f6b7bf4c861"
SOURCE = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/"
AUDIO, TEXT, TOKENIZER = (
    "onnx/audio_model_quantized.onnx",
    "onnx/text_model_quantized.onnx",
    "tokenizer.json",
)
# Size in bytes and SHA-256 of each file at that commit.
FILES = {
    AUDIO: (78155433, "320b831d0043d36aa8cfad0f36b64b7c597fa9ff01a5a9b505e37632923cf9ac"),
    TEXT: (126603263, "045614ce697750cf8876cb965ebfad3ef2d0ae7900dda897d7569f7be86521cd"),
    TOKENIZER: (2108774, "dc239041d98de27ffc3975473a1a23e3db4c937b23c138c38bbc66588bd247e5"),
}
ABOUT = f"""\
Search by sound uses a finished model that runs on this computer. Your sounds aren't sent anywhere
and nothing is trained.

  Model     LAION larger_clap_general, converted to ONNX by {REPOSITORY}
  License   Apache-2.0 for LAION's model. The page with the converted files states no license.
  Download  @SIZE@ from huggingface.co
  Saved in  @FOLDER@

Check your sounds' license first, because once this is set up, every indexed sound is measured, and
so are the ones you add later. To measure only some, press Ctrl+C now and name them:
telescope-mcp setup-sound --only "My Recordings"

Some licenses, including Ocular Sounds', don't allow using the sounds to train, test or evaluate AI.
If you aren't sure that yours allows this, ask the company that sold them.
"""
INSTALL = 'uv tool install "telescope-mcp[sound] @ git+https://github.com/Loganz97/telescope-mcp"'


LICENSES = (
    "Some licenses, including Ocular Sounds', don't allow using the sounds to train, test or "
    "evaluate AI, so check first."
)


def offer(minutes: float) -> str:
    """One line for the assistant to pass on when a library is first indexed."""
    steps = "" if packages_installed() else f"{INSTALL} and then "
    return (
        "Optional: search by sound finds sounds by how they sound, whatever their tags say. To add "
        f"it, the user can run this in a terminal: {steps}telescope-mcp setup-sound. It downloads "
        f"{_megabytes()} and then measures the library in the background, about {minutes:.0f} "
        f"minutes for this one. {LICENSES}"
    )


def _megabytes() -> str:
    return f"{sum(size for size, _ in FILES.values()) / 1e6:.0f} MB"


def folder() -> Path:
    return config.data_dir() / "sound-model"


def path(name: str) -> Path:
    return folder() / Path(name).name


def about() -> str:
    return ABOUT.replace("@SIZE@", _megabytes()).replace("@FOLDER@", str(folder()))


def packages_installed() -> bool:
    return all(importlib.util.find_spec(name) for name in ("onnxruntime", "tokenizers"))


def downloaded() -> bool:
    """Whether every file is there in full. Its contents were checked when it was downloaded."""
    return all(
        path(name).is_file() and path(name).stat().st_size == size
        for name, (size, _) in FILES.items()
    )


def ready() -> bool:
    return downloaded() and packages_installed()


def require() -> None:
    if not packages_installed():
        raise TelescopeError(
            "Search by sound is optional and its packages aren't installed. To add them, the user "
            f"can run this in a terminal: {INSTALL} and then: telescope-mcp setup-sound"
        )
    if not downloaded():
        raise TelescopeError(
            "Search by sound is optional and isn't set up. To turn it on, the user can run this in "
            "a terminal: telescope-mcp setup-sound"
        )


def _digest(file: Path) -> str:
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fetch(name: str, part: Path, size: int, progress: Callable[[str, int, int], None]) -> None:
    """Download into a partial file, going on from where an earlier try stopped."""
    have = part.stat().st_size if part.exists() else 0
    if have >= size:
        return
    headers = {"User-Agent": "telescope-mcp"}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(SOURCE + name, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as answer:
        resumed = answer.status == 206
        have = have if resumed else 0
        with open(part, "ab" if resumed else "wb") as file:
            while have < size and (block := answer.read(min(1 << 18, size - have))):
                file.write(block)
                have += len(block)
                progress(name, have, size)
    if have < size:
        raise OSError("the connection closed early")


def download(progress: Callable[[str, int, int], None] = lambda *_: None) -> list[str]:
    """Get the files that are missing or damaged. Returns the names of the ones downloaded."""
    folder().mkdir(parents=True, exist_ok=True)
    fetched = []
    for name, (size, digest) in FILES.items():
        target = path(name)
        if target.is_file() and target.stat().st_size == size and _digest(target) == digest:
            continue
        part = target.with_name(target.name + ".part")
        try:
            _fetch(name, part, size, progress)
            if _digest(part) != digest:
                part.unlink()
                raise TelescopeError(
                    f"{name} didn't match its checksum, so it was deleted. Run the command again. "
                    "If it happens twice, please report it."
                )
            part.replace(target)
        except (OSError, urllib.error.URLError) as error:
            raise TelescopeError(
                f"The download of {name} stopped: {error}. Run the command again and it will "
                "continue from there."
            ) from error
        fetched.append(name)
    return fetched


def remove() -> None:
    """Delete the model and everything made with it, which turns search by sound off."""
    from . import background, vectors

    background.stop()
    vectors.release()
    try:
        if folder().exists():
            shutil.rmtree(folder())
        vectors.delete()
        for name in ("sound.json", "sound-problem.txt", "sound-map.html", "sound-map-places.json"):
            (config.data_dir() / name).unlink(missing_ok=True)
    except OSError as error:
        raise TelescopeError(
            f"{error.filename} is in use. Close your assistant and run the command again."
        ) from error
