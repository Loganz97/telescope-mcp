"""Search by sound, with a fake model that hears only which mel bands are loud."""

import functools
import hashlib
import http.server
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import soundfile
from conftest import RATE, tone, write_wav

from telescope_mcp import TelescopeError, background, library, similar, sound_model, vectors

LOW, HIGH = 120, 6000


def bands(levels):
    out = np.full((len(levels), vectors.SIZE), 0.0, np.float32)
    out[:, : vectors.MELS] = levels
    return out


def fake_audio(windows):
    return bands(np.maximum(0, windows[:, 0].max(axis=1) + 20) + 1e-3)


def fake_text(texts):
    """Knows two words. Anything else points away from every sound."""
    rows = []
    for text in texts:
        found = [hz for word, hz in (("growl", LOW), ("whistle", HIGH)) if word in text]
        row = np.zeros(vectors.SIZE, np.float32)
        row[-1] = 0 if found else 1
        for hz in found:
            wave = tone(10, hz, channels=1)[0]
            row += _unit(fake_audio(vectors.log_mel(wave)[None, None]))[0]
        rows.append(row)
    return np.stack(rows)


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(sound_model, "packages_installed", lambda: True)
    monkeypatch.setattr(sound_model, "downloaded", lambda: True)
    monkeypatch.setattr(vectors, "encode_audio", fake_audio)
    monkeypatch.setattr(vectors, "encode_text", fake_text)
    yield
    vectors.release()


@pytest.fixture
def tones(tmp_path):
    root = (tmp_path / "Tones").resolve()
    for folder, name, hz, keywords in (
        ("Low", "Engine", LOW, "Growl, Motor"),
        ("Low", "Beast 01", LOW, "Creature"),
        ("Low", "Beast 02", LOW, "Creature"),
        ("High", "Kettle", HIGH, "Steam"),
        ("High", "Bird", HIGH, "Animal"),
    ):
        write_wav(root / folder / f"{name}.wav", tone(1, hz), tracktitle=name, keywords=keywords)
    library.index_library(str(root))
    return root


def titles(result):
    return [item["title"] for item in result["results"]]


def id_of(title):
    """Ids follow the order the system lists files in, which isn't the same everywhere."""
    found = library.search("", group_takes=False)["results"]
    return next(row["id"] for row in found if row["title"] == title)


@pytest.mark.parametrize(
    ("rate", "seconds", "expected"),
    [
        (48000, 0.7, [[[9.72, -8.32, -37.72], [-78.04, -53.08, -100]]]),
        (
            44100,
            26,
            [
                [[9.67, -8.31, -37.73], [-80.74, -55.61, -78.74]],
                [[-24.30, -8.59, -28.48], [-79.77, -55.49, -81.40]],
                [[-21.68, -12.44, -19.51], [-81.65, -57.56, -13.26]],
            ],
        ),
    ],
)
def test_front_end_matches_the_reference(tmp_path, rate, seconds, expected):
    """The expected levels come from a port that was checked against the model's own front end."""
    t = np.arange(round(seconds * rate)) / rate
    sweep = 0.4 * np.sin(2 * np.pi * (200 * t + 3000 / seconds * t * t))
    wave = np.stack([sweep, 0.2 * np.sin(2 * np.pi * 900 * t)]) * np.exp(-t / seconds)
    path = tmp_path / "sweep.wav"
    soundfile.write(path, wave.T, rate, subtype="PCM_24")
    _, levels = vectors.features(path)
    assert levels.shape == (len(expected), 1, 1001, 64)
    picked = levels[:, 0][:, [0, 300]][:, :, [2, 20, 45]]
    assert np.allclose(picked, expected, atol=0.2)


def test_nothing_changes_without_the_model(tones):
    result = library.search("growl")
    assert titles(result) == ["Engine"] and not result["notes"] and not result["more"]
    assert "matched_by_sound_only" not in result and "search_by_sound" not in library.status()
    assert not any(
        "sound match" in why for why in similar.find_similar(id_of("Engine"))["results"][0]["why"]
    )
    ids, matrix = vectors.load_vectors()
    assert ids == [] and matrix.shape == (0, 512)
    with pytest.raises(TelescopeError, match="setup-sound"):
        vectors.index()


def test_indexing_stops_resumes_and_survives_bad_files(tones, model, monkeypatch):
    write_wav(tones / "Bad" / "Silent.wav", tone(1, level=0))
    broken = write_wav(tones / "Bad" / "Broken.wav")
    library.index_library()
    broken.write_bytes(b"x" * broken.stat().st_size)
    turns = iter([True] * 5 + [False])
    first = vectors.index(keep_going=lambda: next(turns))
    assert first == {"measured_now": 5, "skipped": 0}
    # One take of each sound comes before any second take.
    assert "Beast 02.wav" in {row["file_name"] for row in vectors.waiting()}
    assert len(vectors.waiting()) == 2
    assert vectors.index() == {"measured_now": 2, "skipped": 0}
    assert len(vectors.load_vectors()[0]) == 5 and not vectors.waiting()
    monkeypatch.setattr(vectors, "encode_audio", None)  # nothing is made twice
    assert vectors.index()["measured_now"] == 0


def test_vectors_survive_a_move_and_a_new_index(tones, model, tmp_path):
    vectors.index()
    shutil.move(tones, tmp_path / "Moved")
    library.index_library()  # the folder is offline, so its sounds stay
    library.index_library(remove_folder=str(tones))
    assert vectors.load_vectors()[0] == [] and len(vectors.stored()) == 5
    for file in (tmp_path / "home").glob("index.db*"):
        file.unlink()
    library.index_library(str(tmp_path / "Moved"))
    ids, matrix = vectors.load_vectors()
    assert len(ids) == 5 and matrix.shape == (5, 512) and matrix.dtype == np.float32
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1)


def test_words_are_ranked_by_sound_and_tags_together(tones, model):
    write_wav(tones / "High" / "Wrong.wav", tone(1, HIGH), tracktitle="Wrong", keywords="Growl")
    library.index_library()
    vectors.index()
    result = library.search("growl")
    # The wrongly tagged one stays in the results, below what sounds right.
    assert titles(result) == ["Engine", "Beast 01", "Wrong"]
    assert [item["matched_by"] for item in result["results"]] == ["both", "sound", "tags"]
    assert (result["matching_sounds"], result["matched_by_sound_only"]) == (2, 1)
    beast, wrong = result["results"][1:]
    assert beast["match_strength"] == "strong" and beast["take_count"] == 2
    assert "sound_match" not in wrong
    # A typo that the tag search corrects is corrected here too.
    assert titles(library.search("growll")) == ["Engine", "Beast 01", "Wrong"]


def test_partial_tag_matches_get_part_of_the_bonus(tones, model):
    write_wav(tones / "Low" / "Dog.wav", tone(1, LOW), tracktitle="Dog", keywords="Growl, Angry")
    library.index_library()
    vectors.index()
    assert titles(library.search("angry growl")) == ["Dog", "Engine", "Beast 01"]


def test_tag_matches_without_a_vector_keep_their_place(tones, model):
    vectors.index()
    with vectors._store() as db:
        db.execute("DELETE FROM vectors WHERE file_name = 'Engine.wav'")
    result = library.search("growl whistle")
    assert "Engine" in titles(result)
    assert any("1 sounds" in note for note in result["notes"])
    rows = {i: {"folder": "", "file_name": str(i), "size": i} for i in range(8)}
    with vectors._store() as db:
        db.execute("DELETE FROM vectors")
        for i, level in enumerate((0.9, 0.8, None, 0.6, 0.5, 0.4, None, 0.3)):
            if level is not None:
                vector = np.zeros(vectors.SIZE, np.float32)
                vector[-1], vector[0] = level, np.sqrt(1 - level**2)
                start = np.zeros(1).tobytes()
                values = [str(i), i, vectors.VERSION, start, vector.tobytes()]
                db.execute("INSERT INTO vectors VALUES (?, ?, ?, ?, ?)", values)
    with library.connect() as db:
        db.execute("DELETE FROM sounds")
        for i in rows:
            db.execute(
                "INSERT INTO sounds (id, path, root, folder, file_name, size) "
                "VALUES (?, ?, '', '', ?, ?)",
                [i, str(i), str(i), i],
            )
    found, _ = vectors.search("anything", rows, list(rows), dict.fromkeys(rows, 1.0))
    assert (
        list(found) == list(rows) and found[2] is None and found[0].closeness == pytest.approx(0.9)
    )


def test_a_real_word_is_not_taken_for_a_typo(tones, model):
    vectors.index()
    write_wav(tones / "Low" / "Thistle.wav", tone(1, LOW), tracktitle="Thistle", keywords="Plant")
    library.index_library()
    result = library.search("whistle")
    assert titles(result)[0] in ("Kettle", "Bird") and "Thistle" in titles(result)
    assert not any("was used" in note for note in result["notes"])
    assert any("similar word" in note for note in result["notes"])


def test_paging_filters_and_literal_searches(tones, model):
    vectors.index()
    pages = [library.search("growl", limit=1, offset=i, group_takes=False) for i in range(4)]
    assert [titles(page) for page in pages] == [["Engine"], ["Beast 01"], ["Beast 02"], []]
    assert [page["more"] for page in pages] == [True, True, False, False]
    assert titles(library.search("growl", exclude="creature")) == ["Engine"]
    assert titles(library.search("growl", folder="High")) == []
    for options in ({"field": "keywords"}, {"match": "contains"}, {"match": "starts_with"}):
        literal = library.search("growl", **options)
        assert titles(literal) == ["Engine"]
        assert "matched_by" not in literal["results"][0] and not literal["notes"]


def test_nonsense_finds_nothing_and_a_broken_model_leaves_the_tags(tones, model, monkeypatch):
    vectors.index()
    assert titles(library.search("qwrtzx")) == []

    def fail(texts):
        raise TelescopeError("It broke.")

    monkeypatch.setattr(vectors, "encode_text", fail)
    result = library.search("growl")
    assert titles(result) == ["Engine"] and "It broke." in result["notes"][0]


def test_similar_sounds_use_vectors_and_mix_with_the_rest(tones, model, monkeypatch):
    engine = str(tones / "Low" / "Engine.wav")
    vectors.index()
    full = similar.find_similar(engine)
    assert titles(full)[0] == "Beast 01"
    assert full["results"][0]["why"][0].startswith("sound match 1.00")
    assert not full["notes"]
    brighter = similar.find_similar(engine, steer=["brighter"])
    assert set(titles(brighter)) == {"Kettle", "Bird"}
    assert brighter["results"][0]["why"][0].startswith("brighter")
    with vectors._store() as db:
        db.execute("DELETE FROM vectors WHERE file_name LIKE 'Beast%' OR file_name = 'Bird.wav'")
    mixed = similar.find_similar(engine)
    assert titles(mixed)[0] == "Beast 01"
    assert any("placed by simpler measurements" in why for why in mixed["results"][0]["why"])
    assert any("1 of 4 sounds" in note for note in mixed["notes"])


def test_a_long_file_is_found_by_its_best_part(tones, model):
    quiet = tone(42, 700, level=0.05)
    quiet[:, 24 * RATE : 27 * RATE] = tone(3, HIGH)
    write_wav(tones / "Long" / "Night.wav", quiet, tracktitle="Night")
    library.index_library()
    vectors.index()
    night = next(row for row in library.search("whistle")["results"] if row["title"] == "Night")
    assert night["matched_by"] == "sound" and night["listen_from"] == 20
    assert "listen_from" not in library.search("growl")["results"][0]
    kettle = similar.find_similar(str(tones / "High" / "Kettle.wav"))["results"]
    assert next(row for row in kettle if row["title"] == "Night")["listen_from"] == 20
    ids, matrix = vectors.load_vectors()
    assert matrix.shape == (len(ids), 512) and np.allclose(np.linalg.norm(matrix, axis=1), 1)


def test_windows_cover_the_file_up_to_the_cap():
    assert vectors._starts(80, 100) == [0]
    assert vectors._starts(250, 100) == [0, 100, 150]
    capped = vectors._starts(100_000, 100)
    assert len(capped) == vectors.MAX_WINDOWS and (capped[0], capped[-1]) == (0, 99_900)


# Titles and tags read by the model


@pytest.fixture
def small(monkeypatch):
    """Lets the tiny test library use the averages that a real one needs 100 sounds for."""
    monkeypatch.setattr(vectors, "SMALL_LIBRARY", 3)


def test_text_vectors_help_and_missing_text_is_not_held_back():
    axes = np.eye(vectors.SIZE, dtype=np.float32)
    audio = {"tagged": axes[0], "bare": axes[0], "other": axes[1]}
    space = vectors.Space(audio, {"tagged": axes[2], "other": axes[3]})
    reference = space.places["tagged"]
    scores = {key: space.alike(reference, place) for key, place in space.places.items()}
    assert scores["tagged"] > scores["bare"] > 0 > scores["other"]
    centered = axes[0] - np.mean(list(audio.values()), axis=0)
    assert np.allclose(space.places["bare"].text, vectors.STAND_IN * centered)


def test_only_real_words_count_as_text():
    def text(title, keywords):
        return vectors.text_of({"title": title, "keywords": keywords})

    assert text("Door Slam.wav", "wood,  heavy,") == "Door Slam. wood, heavy"
    assert text("Vol. 2 Rain", "") == "Vol. 2 Rain" and text("", "rain") == "rain"
    assert text("0412_07.WAV", "") == text("", None) == ""


def test_changed_tags_are_read_again_without_the_audio(tones, model, monkeypatch):
    vectors.index()
    before = vectors.texts()
    assert "Engine. Growl, Motor" in before and not vectors.texts_waiting()
    with library.connect() as db:
        db.execute("UPDATE sounds SET keywords = 'whistle' WHERE title = 'Engine'")
    assert vectors.texts_waiting() == ["Engine. whistle"] and not vectors.waiting()
    monkeypatch.setattr(vectors, "encode_audio", None)
    background.run()
    assert not vectors.texts_waiting() and vectors.texts().keys() - before == {"Engine. whistle"}


def test_a_small_library_uses_the_plain_ranking(tones, model, monkeypatch):
    vectors.index()

    def score():
        found = library.search("growl")["results"][0]
        assert found["title"] == "Engine"
        return similar.find_similar(id_of("Engine"))["results"]

    monkeypatch.setattr(vectors.Space, "__init__", None)  # any use of the averages fails
    score()
    monkeypatch.setattr(vectors, "SMALL_LIBRARY", 5)
    with pytest.raises(TypeError):
        score()


# Marks


def test_marks_move_the_ranking_and_leave_the_judged_sounds_out(tones, model, small):
    write_wav(tones / "Low" / "Rumble.wav", tone(1, LOW), tracktitle="Rumble", keywords="Earth")
    write_wav(tones / "High" / "Flute.wav", tone(1, HIGH), tracktitle="Flute", keywords="Air")
    library.index_library()
    vectors.index()
    ids = {row["title"]: row["id"] for row in library.search("", group_takes=False)["results"]}
    plain = titles(similar.find_similar(ids["Engine"]))
    assert plain.index("Rumble") < plain.index("Flute") and "Beast 01" in plain
    marks = {"more_like": [ids["Kettle"]], "less_like": [ids["Beast 01"]]}
    after = titles(similar.find_similar(ids["Engine"], match_on="sound_only", **marks))
    assert not {"Kettle", "Beast 01", "Beast 02"} & set(after)
    assert after.index("Flute") < after.index("Rumble")
    words = library.search("growl whistle", **marks)
    assert not {"Kettle", "Beast 01", "Beast 02"} & set(titles(words))
    assert titles(words).index("Flute") < titles(words).index("Rumble")
    alone = library.search("growl whistle", group_takes=False, **marks)
    assert "Beast 02" in titles(alone)  # another take is its own result here


def test_marks_that_cannot_help_say_so(tones, model):
    engine, beast, kettle = map(id_of, ("Engine", "Beast 01", "Kettle"))
    literal = library.search("creature", field="keywords", less_like=[beast], group_takes=False)
    assert len(literal["results"]) == 1 and "didn't change the order" in literal["notes"][-1]
    assert (
        "didn't change the order" in similar.find_similar(engine, more_like=[kettle])["notes"][-1]
    )
    vectors.index(folder="Low")
    assert "1 of the marked" in " ".join(library.search("growl", more_like=[kettle])["notes"])
    with pytest.raises(TelescopeError, match="both"):
        similar.find_similar(engine, more_like=[beast], less_like=[beast])
    with pytest.raises(TelescopeError):
        library.search("growl", more_like=[999])


def test_blending_keeps_each_kind_in_its_place():
    by_measure = np.array([1.0, 2.0, 3.0, 0.5, 2.5, 4.0])
    by_sound = np.array([0.1, 0.2, 0.3, np.nan, np.nan, np.nan])
    blended = similar._blend(by_measure, by_sound)
    assert np.argsort(blended).tolist() == [3, 0, 1, 4, 2, 5]
    assert blended[4] == pytest.approx(0.25)
    assert similar._blend(by_measure, np.full(6, np.nan)) is by_measure


class Files(http.server.SimpleHTTPRequestHandler):
    """Serves files, and the rest of one when asked to resume."""

    asked: ClassVar[list] = []

    def do_GET(self):
        body = Path(self.translate_path(self.path)).read_bytes()
        start = int(self.headers.get("Range", "bytes=0-")[6:-1])
        self.asked.append((self.path, start))
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])

    def log_message(self, *args):
        pass


def test_setup_resumes_checks_and_removes(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    good = {name: name.encode() * 1000 for name in ("a.onnx", "b.json")}
    for name, body in good.items():
        (source / name).write_bytes(body)
    files = {name: (len(b), hashlib.sha256(b).hexdigest()) for name, b in good.items()}
    monkeypatch.setattr(sound_model, "FILES", files)
    monkeypatch.setattr(sound_model, "packages_installed", lambda: True)
    monkeypatch.setattr(Files, "asked", [])
    handler = functools.partial(Files, directory=str(source))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setattr(sound_model, "SOURCE", f"http://127.0.0.1:{server.server_port}/")
        sound_model.folder().mkdir(parents=True)
        (sound_model.folder() / "a.onnx.part").write_bytes(good["a.onnx"][:1500])
        (source / "b.json").write_bytes(b"x" * len(good["b.json"]))
        with pytest.raises(TelescopeError, match="checksum"):
            sound_model.download()
        assert not sound_model.ready() and not list(sound_model.folder().glob("*.part"))
        (source / "b.json").write_bytes(good["b.json"])
        assert sound_model.download() == ["b.json"]
        assert sound_model.ready() and sound_model.download() == []
        server.shutdown()
    assert Files.asked == [("/a.onnx", 1500), ("/b.json", 0), ("/b.json", 0)]
    assert sound_model.path("a.onnx").read_bytes() == good["a.onnx"]
    with vectors._store():
        pass
    background.change(only=["x"])
    sound_model.remove()
    assert not sound_model.folder().exists() and not vectors.stored()
    assert background.settings() == background.Settings()


def test_the_model_is_let_go_when_idle(monkeypatch):
    monkeypatch.setattr(vectors, "_load", lambda name: object())
    monkeypatch.setattr(vectors, "IDLE_SECONDS", 0.05)
    with vectors._model("a"):
        assert vectors._loaded
    vectors._timer.join(5)
    assert not vectors._loaded


# The background process


@pytest.fixture
def launched(monkeypatch):
    """Records the processes that would start."""
    calls = []

    class Fake:
        def __init__(self, command, **options):
            calls.append((command, options))

        def poll(self):
            return 0

    monkeypatch.setattr(background.subprocess, "Popen", Fake)
    monkeypatch.setattr(background, "_started", None)
    return calls


def test_a_first_library_offers_search_by_sound_once(tones, launched, monkeypatch):
    write_wav(tones.parent / "More" / "New.wav")
    offer = background.after_indexing(library.index_library(str(tones.parent / "More")))
    line = offer["optional_next_step"]
    assert "setup-sound" in line and "MB" in line and "minutes" in line and "license" in line
    write_wav(tones / "Low" / "Another.wav")
    for _ in range(2):
        assert "optional_next_step" not in background.after_indexing(library.index_library())
    assert not launched


def test_new_sounds_start_a_quiet_process(tones, model, launched):
    result = background.after_indexing(library.index_library())
    assert result["search_by_sound"]["waiting"] == 5
    ((command, options),) = launched
    assert command[-2:] == ["-m", "telescope_mcp.background"]
    assert options["stdout"] == options["stderr"] == options["stdin"] == subprocess.DEVNULL
    if sys.platform == "win32":
        assert options["creationflags"] & subprocess.CREATE_NO_WINDOW
        assert options["creationflags"] & subprocess.BELOW_NORMAL_PRIORITY_CLASS
    background.run()
    assert library.status()["search_by_sound"] == {
        "state": "up to date", "measured": 5, "waiting": 0,
    }  # fmt: skip
    assert "search_by_sound" not in background.after_indexing(library.index_library())
    assert len(launched) == 1


def test_only_one_measures_at_a_time_and_a_crash_frees_the_lock(tones, model, monkeypatch):
    monkeypatch.setattr(background, "LOCK_WAIT_SECONDS", 0)
    hold = (
        "from telescope_mcp import background\n"
        "with background.alone() as mine:\n    print(mine, flush=True)\n    input()"
    )
    other = subprocess.Popen(
        [sys.executable, "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert other.stdout.readline().strip() == "True"
        background.run()
        assert not vectors.stored()
        assert background.status()["state"] == "measuring in the background"
    finally:
        other.kill()
        other.communicate()
    monkeypatch.setattr(background, "LOCK_WAIT_SECONDS", 5)
    background.run()
    assert len(vectors.stored()) == 5


def test_pausing_stops_the_work_and_only_limits_it(tones, model, launched, monkeypatch):
    make = vectors._make

    def pause_after_one(*args):
        background.change(automatic=False)
        return make(*args)

    background.change(only=["low"])
    with monkeypatch.context() as patch:
        patch.setattr(vectors, "_make", pause_after_one)
        background.run()
    assert len(vectors.stored()) == 1
    assert background.status()["state"] == "paused" and not background.start(rescan=True)
    background.change(automatic=True)
    background.run()
    assert {name for name, _ in vectors.stored()} == {"Engine.wav", "Beast 01.wav", "Beast 02.wav"}
    (background.config.data_dir() / "sound.json").write_text("{damaged")
    assert not background.settings().automatic


def test_the_process_rescans_and_reports_problems(tones, model, monkeypatch):
    write_wav(tones / "High" / "New.wav", tone(1, HIGH))
    (tones / "High" / "Bird.wav").unlink()
    background.run(rescan=True)
    assert "New.wav" in {name for name, _ in vectors.stored()}
    assert library.search("animal")["matching_sounds"] == 0
    assert not library.rescan_if_changed()
    tones.rename(tones.with_name("Away"))
    tones.mkdir()  # as an empty mount point
    assert not library.rescan_if_changed() and library.status()["total_sounds"] == 5

    def fail(windows):
        raise TelescopeError("It broke.")

    monkeypatch.setattr(vectors, "encode_audio", fail)
    (tones.with_name("Away")).rename(tones.with_name("Again"))
    write_wav(tones.with_name("Again") / "Newer.wav")
    library.index_library(str(tones.with_name("Again")))
    background.run()
    assert background.status()["problem"] == "It broke."


def test_the_process_prints_nothing(tones, tmp_path):
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import test_sound as fake
from telescope_mcp import background, sound_model, vectors
sound_model.ready = lambda: True
sound_model.require = lambda: None
vectors.encode_audio = fake.fake_audio
vectors.encode_text = fake.fake_text
background.run(rescan=True)
"""
    done = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).parent)],
        check=False,
        capture_output=True,
        timeout=60,
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, b"", b"")
    assert len(vectors.stored()) == 5
