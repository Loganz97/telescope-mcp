"""Lays a sound library out as a map: sounds that sound alike sit near each other.

The layout follows UMAP (McInnes, Healy and Melville, 2018): a graph of nearest neighbors with
fuzzy weights, then points that attract along its edges and repel from random others. This is a
compact version in NumPy and SciPy, and it trains no neural network.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import numpy as np

from . import TelescopeError, config, library

Look = Literal["atlas", "desk", "pads"]

COMPONENTS = 64
NEIGHBORS = 15
SEED = 7
REPEL = 5  # random sounds each edge pushes away from
RATE = 0.3
# The curve 1 / (1 + A * d^(2B)) that turns distance on the map into closeness. These values fit
# UMAP's min_dist of 0.25, which keeps dots from piling up.
A, B = 1.1214, 1.0575
LINKS = 8  # nearest sounds listed and linked for each sound
LEAST_SHARE = 0.25  # of a group's sounds must have the word it's named after
MAX_TREE = 5000  # larger libraries are grouped in two steps, since a tree needs every distance
TURN_ON = (
    "The sound map needs search by sound, and no sound in this library has been measured for it "
    "yet. Turn on search by sound, let it finish, and then ask for the map again."
)


def principal_components(vectors: np.ndarray, count: int = COMPONENTS) -> np.ndarray:
    """The vectors along their directions of most variance, strongest first."""
    centered = np.asarray(vectors, dtype=np.float64)
    centered = centered - centered.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    axes = axes[:, ::-1][:, : min(count, *centered.shape)]
    # An axis can point either way, so pick one, or the map could come out mirrored.
    strongest = np.abs(axes).argmax(axis=0)
    axes = axes * np.where(axes[strongest, np.arange(axes.shape[1])] < 0, -1.0, 1.0)
    return (centered @ axes).astype(np.float32)


def nearest(points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Each point's nearest others and their distances, closest first."""
    total = len(points)
    count = min(count, total - 1)
    squares = (points**2).sum(axis=1)
    order = np.empty((total, count), dtype=np.int32)
    distances = np.empty((total, count), dtype=np.float32)
    for start in range(0, total, 1024):
        rows = np.arange(start, min(start + 1024, total))
        block = squares[rows, None] + squares - 2 * points[rows] @ points.T
        block[np.arange(len(rows)), rows] = np.inf
        near = np.argpartition(block, count - 1, axis=1)[:, :count]
        values = np.take_along_axis(block, near, axis=1)
        rank = np.lexsort((near, values), axis=1)
        order[rows] = np.take_along_axis(near, rank, axis=1)
        distances[rows] = np.sqrt(np.maximum(np.take_along_axis(values, rank, axis=1), 0))
    return order, distances


def _fuzzy_edges(order: np.ndarray, distances: np.ndarray) -> Any:
    """The neighbor graph, with each edge weighted by how close it is for its own surroundings."""
    from scipy import sparse

    total, count = order.shape
    closest = distances[:, :1]
    gap = np.maximum(distances - closest, 0)
    # Find the scale that gives every point the same total weight, by bisection.
    low, high = np.full((total, 1), 1e-6), np.full((total, 1), 1e3)
    target = np.log2(max(count, 2))
    for _ in range(50):
        scale = np.sqrt(low * high)
        too_wide = np.exp(-gap / scale).sum(axis=1, keepdims=True) > target
        high, low = np.where(too_wide, scale, high), np.where(too_wide, low, scale)
    weights = np.exp(-gap / np.sqrt(low * high))
    rows = np.repeat(np.arange(total), count)
    graph = sparse.csr_matrix((weights.ravel(), (rows, order.ravel())), shape=(total, total))
    return (graph + graph.T - graph.multiply(graph.T)).tocsr()


def _start(graph: Any, components: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """First positions, from the graph's broadest divisions or else the two main components."""
    from scipy import sparse
    from scipy.sparse import csgraph, linalg

    flat = np.zeros((len(components), 2))
    flat[:, : components.shape[1]] = components[:, :2]
    pieces, _ = csgraph.connected_components(graph, directed=False)
    if pieces == 1 and len(components) > 50:
        root = 1 / np.sqrt(np.asarray(graph.sum(axis=1)).ravel())
        scaled = sparse.diags(root) @ graph @ sparse.diags(root)
        try:
            _, found = linalg.eigsh(scaled, k=3, which="LA", v0=1 / root, tol=1e-4)
            flat = found[:, 1::-1]
            flat = flat * np.sign(flat[np.abs(flat).argmax(axis=0), [0, 1]])
        except linalg.ArpackError:
            pass
    flat = 10 * flat / max(np.abs(flat).max(), 1e-9)
    return flat + rng.normal(scale=1e-3, size=flat.shape)


def layout(vectors: np.ndarray, epochs: int | None = None) -> np.ndarray:
    """A position on the map for each vector. The same vectors always give the same map."""
    total = len(vectors)
    if total < 3:
        return np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)[:total]
    components = principal_components(vectors)
    rng = np.random.default_rng(SEED)
    graph = _fuzzy_edges(*nearest(components, NEIGHBORS))
    points = _start(graph, components, rng).astype(np.float32)
    edges = graph.tocoo()
    heads, tails = edges.row.astype(np.int64), edges.col.astype(np.int64)
    chance = (edges.data / edges.data.max()).astype(np.float32)
    epochs = epochs or (500 if total <= MAX_TREE else 200)
    for epoch in range(epochs):
        chosen = rng.random(len(chance), dtype=np.float32) < chance
        head, tail = heads[chosen], tails[chosen]
        step = points[head] - points[tail]
        square = (step**2).sum(axis=1)
        pull = np.zeros_like(square)
        apart = square > 0
        pull[apart] = -2 * A * B * square[apart] ** (B - 1) / (1 + A * square[apart] ** B)
        step = np.clip(step * pull[:, None], -4, 4)
        moves = _summed(head, step, total) - _summed(tail, step, total)
        head = np.repeat(head, REPEL)
        step = points[head] - points[rng.integers(0, total, len(head))]
        square = (step**2).sum(axis=1)
        push = 2 * B / ((0.001 + square) * (1 + A * square**B))
        moves += _summed(head, np.clip(step * push[:, None], -4, 4), total)
        points += (RATE * (1 - epoch / epochs) * moves).astype(np.float32)
    return _level(points)


def _summed(rows: np.ndarray, steps: np.ndarray, total: int) -> np.ndarray:
    return np.stack([np.bincount(rows, steps[:, axis], total) for axis in (0, 1)], axis=1)


def _level(points: np.ndarray) -> np.ndarray:
    """Turn the map so its long side is horizontal, which suits a screen."""
    points = points - points.mean(axis=0)
    _, axes = np.linalg.eigh(points.T @ points)
    long = axes[:, 1] * (1 if axes[np.abs(axes[:, 1]).argmax(), 1] > 0 else -1)
    return points @ np.array([[long[0], -long[1]], [long[1], long[0]]], dtype=np.float32)


def group(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A broad group and a finer one inside it for each vector, numbered from the largest."""
    from scipy.cluster import hierarchy, vq

    total = len(vectors)
    if total < 3:
        return np.zeros(total, dtype=int), np.zeros(total, dtype=int)
    member = np.arange(total)
    centers = np.asarray(vectors, dtype=np.float64)
    if total > MAX_TREE:
        components = principal_components(vectors).astype(np.float64)
        first = np.random.default_rng(SEED).choice(total, 2000, replace=False)
        centers, _ = vq.kmeans2(components, components[np.sort(first)], iter=8, minit="matrix")
        used, member = np.unique(vq.vq(components, centers)[0], return_inverse=True)
        centers = centers[used]
    tree = hierarchy.linkage(centers, "ward")
    broad = min(max(round(0.8 * math.sqrt(total)), 2), 40)
    fine = max(total // 9, broad)
    return tuple(
        _by_size(hierarchy.fcluster(tree, count, "maxclust")[member]) for count in (broad, fine)
    )


def _by_size(groups: np.ndarray) -> np.ndarray:
    _, first, member, sizes = np.unique(
        groups, return_index=True, return_inverse=True, return_counts=True
    )
    rank = np.empty(len(sizes), dtype=int)
    rank[np.lexsort((first, -sizes))] = np.arange(len(sizes))
    return rank[member]


# Naming groups


def _terms(sound: dict[str, Any]) -> dict[str, str]:
    """A sound's keywords and categories, as {lowercase: the way the library writes it}."""
    found: dict[str, str] = {}
    for column in ("category", "subcategory", "vendor_category", "keywords"):
        for term in re.split(r"[,;|/]", sound.get(column) or ""):
            term = re.sub(r"[\s_]+", " ", term).strip()
            if 2 < len(term) <= 32 and not term.isdigit():
                found.setdefault(term.lower(), term)
    return found


def _written(term: str) -> str:
    return term[0].upper() + (term[1:].lower() if term.isupper() else term[1:])


def name_groups(sounds: list[dict[str, Any]], member: np.ndarray) -> list[dict[str, Any]]:
    """Name each group with words from the library that are common inside it and rare outside.

    A word needs to be on at least a quarter of the group's sounds. A group with no such word gets
    an empty name, because a made-up one would mislead.
    """
    terms = [_terms(sound) for sound in sounds]
    everywhere = Counter(term for own in terms for term in own)
    spelling: dict[str, str] = {}
    for own in terms:
        for term, written in own.items():
            spelling.setdefault(term, written)
    inside: list[Counter[str]] = [Counter() for _ in range(int(member.max(initial=-1)) + 1)]
    sizes = np.bincount(member, minlength=len(inside))
    for index, own in zip(member, terms, strict=True):
        inside[index].update(own.keys())
    named = []
    taken: set[str] = set()
    for counts, size in zip(inside, sizes, strict=True):
        ranked = []
        for term, count in counts.items():
            share = count / size
            lift = share * len(sounds) / everywhere[term]
            if count >= min(2, size) and share >= LEAST_SHARE and lift >= 1.5:
                ranked.append((-share * math.log2(lift), term))
        ranked.sort()
        name, first = "", ""
        parts: list[str] = []
        for score, term in ranked:
            # One word is enough, unless the next is nearly as telling or the name is taken.
            if name and name not in taken and (len(parts) > 1 or score > 0.6 * ranked[0][0]):
                break
            if any(_same_word(term, other) for other in parts):
                continue
            parts.append(term)
            first = first or term
            name = ", ".join([_written(spelling[first]), *(spelling[t].lower() for t in parts[1:])])
        taken.add(name)
        named.append({"name": name, "sounds": int(size), "sounds_with_the_word": counts[first]})
    return named


def _same_word(one: str, other: str) -> bool:
    """Whether two terms repeat each other, such as "footstep" and "wood footsteps"."""
    stems = [{word[:4] for word in re.findall(r"[^\W_]+", term)} for term in (one, other)]
    return bool(stems[0] & stems[1])


# The page


def _address(path: str, beside: Path | None) -> tuple[str, str]:
    """The URL of a sound's folder, and its file name."""
    folder = Path(path).parent
    if beside and folder.is_relative_to(beside):
        relative = folder.relative_to(beside).as_posix()
        return ("" if relative == "." else quote(relative) + "/"), Path(path).name
    return folder.as_uri() + "/", Path(path).name


def _column(values: list[str]) -> dict[str, Any]:
    """Text that repeats a lot, stored once each with an index per sound."""
    names = sorted(set(values))
    place = {name: index for index, name in enumerate(names)}
    return {"names": names, "of": [place[value] for value in values]}


def build_page(
    sounds: list[dict[str, Any]],
    vectors: np.ndarray,
    look: Look = "atlas",
    beside: Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """The whole map as one HTML document, and its groups.

    Sounds are rows of the index. Files under `beside` get relative links, so a folder that holds
    both the page and its sounds can be moved.
    """
    points = layout(vectors)
    broad, fine = group(vectors)
    groups, parts = name_groups(sounds, broad), name_groups(sounds, fine)
    near, _ = nearest(np.asarray(vectors, dtype=np.float32), LINKS)
    places = [_address(sound["path"], beside) for sound in sounds]
    data = {
        "look": look,
        "id": [sound["id"] for sound in sounds],
        "title": [sound["title"] or Path(sound["file_name"]).stem for sound in sounds],
        "folder": _column([sound["folder"] or "" for sound in sounds]),
        "library": _column([sound["library"] or "" for sound in sounds]),
        "category": _column([_category(sound) for sound in sounds]),
        "seconds": [round(sound["duration"] or 0, 2) for sound in sounds],
        "words": [
            " ".join(sound.get(name) or "" for name in library.TEXT_COLUMNS) for sound in sounds
        ],
        "home": _column([folder for folder, _ in places]),
        "file": [name for _, name in places],
        "x": [round(float(x), 3) for x in points[:, 0]],
        "y": [round(float(y), 3) for y in points[:, 1]],
        "group": broad.tolist(),
        "part": fine.tolist(),
        "groups": [[item["name"], item["sounds_with_the_word"]] for item in groups],
        "parts": [item["name"] for item in parts],
        "near": near.tolist(),
    }
    return render(data), groups


def _category(sound: dict[str, Any]) -> str:
    text = (sound.get("category") or "").replace("_", " ").strip()
    return _written(text) if text else ""


def render(data: dict[str, Any]) -> str:
    """Put the data into the page. File names are untrusted, so no character in them can end the
    data block, and the page's script only ever shows them as text."""
    page = Path(__file__).with_name("soundmap.html").read_text(encoding="utf-8")
    script = page.split("<script>")[1].split("</script>")[0]
    allowed = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for character in "<>&\u2028\u2029":
        text = text.replace(character, f"\\u{ord(character):04x}")
    # A name can hold half of a surrogate pair, which UTF-8 can't store.
    text = text.encode("utf-8", "replace").decode("utf-8")
    before, after = page.replace("@SCRIPT@", allowed).split("@DATA@")
    return before + text + after


def _open(path: Path) -> None:
    """Open the page in the default browser, without letting it write to our standard output."""
    quiet: dict[str, Any] = {
        "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
    }  # fmt: skip
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)], **quiet)


def _measured() -> tuple[list[int], np.ndarray]:
    try:
        from . import vectors
    except ImportError:
        return [], np.zeros((0, 512), dtype=np.float32)
    return vectors.load_vectors()


def show(look: Look = "atlas", open_page: bool = True) -> dict[str, Any]:
    ids, vectors = _measured()
    with library.connect() as db:
        rows = {row["id"]: dict(row) for row in db.execute("SELECT * FROM sounds")}
    kept = [index for index, sound in enumerate(ids) if sound in rows]
    if not kept:
        return {"sounds_on_map": 0, "message": TURN_ON}
    page, groups = build_page([rows[ids[i]] for i in kept], np.asarray(vectors)[kept], look)
    path = config.data_dir() / "sound-map.html"
    draft = path.with_suffix(".tmp")
    draft.write_text(page, encoding="utf-8", newline="\n")
    draft.replace(path)
    result: dict[str, Any] = {
        "path": str(path),
        "sounds_on_map": len(kept),
        "sounds_not_measured": len(rows) - len(kept),
        "groups": groups,
    }
    if open_page:
        try:
            _open(path)
        except OSError as error:
            raise TelescopeError(
                f"The map is saved at {path}, but no browser opened: {error.strerror or error}. "
                "Open that file in a browser."
            ) from error
    return result
