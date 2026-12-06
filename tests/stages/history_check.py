"""CPU check of History -> Staged (review B1): the result opened in the Staged tab is the file chosen in History, with
the settings that made it, and a click names its result even when the list changed meanwhile.

A job is written by hand: one texture with a photo reprojection applied with landmarks, one whose reprojection was
skipped (its GLB is a copy of the original) and two textures with the same model, seed and budget. History's and the
Staged tab's registered callbacks run on it (scan, select, open_result, the catalogue's click).

Usage: python tests/stages/history_check.py      (CHECK_TRACEBACK=1 for the tracebacks)
"""
import shutil
import time

from ui_harness import UI, Checks, artifact, select, sha, touch, value, write_glb

from PIL import Image

from stages.trellis2 import STATE_FORMAT

ui = UI()
check = Checks("history_check")
SCAN, PICK, OPEN = ui.fn("scan"), ui.fn("select"), ui.fn("open_result")
CHOSEN = PICK.outputs[6]                                # the State that "Open in the Staged tab" opens
TX = dict(zip(("job", "shown", "view", "file", "info", "stats", "gallery", "items", "card"),
              ui.fn("finish_texture").outputs))
REPROJ = ui.component("Project the photo onto the front")
LANDMARKS = ui.component("Align faces with landmarks (MediaPipe, Apache-2.0)")
TEX = {"seed": 42, "steps": 12, "texture_size": 2048, "faces": 200000, "simplifier": "auto", "normal_map": True,
       "remove_hidden": True, "alpha_mask": False, "extra": {}}
MINUTE = (int(time.time()) // 60) * 60 - 7200            # every file in the same minute: the captions do not differ


def make_job(name):
    job = ui.staged / name
    job.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(job / "input.png")
    artifact(job / "background" / "birefnet",
             {"stage": "background", "model": "birefnet", "label": "BiRefNet", "params": {}, "parent": None},
             [lambda f: Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(f / "rgba.png")])
    artifact(job / "shape" / "trellis2_512-s42",
             {"stage": "shape", "model": "trellis2_512", "label": "TRELLIS.2 512", "params": {"seed": 42, "steps": 12,
              "extra": {}}, "parent": "background/birefnet", "state_format": STATE_FORMAT, "faces": 12,
              "info": {"pipeline": "512", "steps": 12}},
             [lambda f: write_glb(f / "mesh.glb"), lambda f: write_glb(f / "preview.glb")])
    return job


def texture(job, name, size, at, post=None):
    """A texture result (GLB of a box of side `size`) and, with `post`, its photo reprojection."""
    folder = artifact(job / "texture" / name,
                      {"stage": "texture", "model": "trellis2", "label": "TRELLIS.2 (native, for TRELLIS.2 shapes)",
                       "params": TEX, "parent": "shape/trellis2_512-s42", "background": "background/birefnet",
                       "info": {"seed": 42, "steps": 12, "texture_fill": "gpu", "bvh": "gpu"}},
                      [lambda f: write_glb(f / "model.glb", size)])
    touch(folder / "model.glb", at)
    if post:
        applied, landmarks = post
        glb = (lambda f: write_glb(f / "model.glb", size + 0.5)) if applied else \
            (lambda f: shutil.copyfile(folder / "model.glb", f / "model.glb"))
        p = artifact(folder / "post" / "reproject",
                     {"stage": "post", "model": "reproject", "label": "Photo reprojection (front view)",
                      "params": {"landmarks": landmarks}, "parent": f"texture/{name}",
                      "background": "background/birefnet",
                      "info": {"applied": applied, "reason": "" if applied else "silhouette IoU 0.61 < 0.88"}}, [glb])
        touch(p / "model.glb", at + 1)
    return folder


job = make_job("20261206-101500")
applied = texture(job, "trellis2", 1.0, MINUTE + 10, post=(True, True))
skipped = texture(job, "trellis2-2", 2.0, MINUTE + 20, post=(False, False))
twin_a = texture(job, "trellis2-3", 3.0, MINUTE + 30)
twin_b = texture(job, "trellis2-4", 4.0, MINUTE + 31)


def scan(kind="texture"):
    out = SCAN.fn(kind, None)
    return out[1]                                        # {"kind", "rows": [[path, folder, caption], ...]}


def row(listed, path):
    i = next(i for i, r in enumerate(listed["rows"]) if r[0] == str(path))
    return i, listed["rows"][i][2]


def open_in_staged(path):
    """History: click on `path`, then "Open in the Staged tab". Returns (History's details, the Staged page)."""
    listed = scan()
    details = ui.call("select", listed, select(*row(listed, path)))
    return details, ui.call("open_result", details[CHOSEN])


def shown(page, path):
    """The Staged tab shows and offers for download the file `path`, the same bytes."""
    assert page[TX["file"]] == str(path), f"opened {page[TX['file']]}, chosen {path}"
    assert page[TX["view"]] == str(path)
    assert sha(page[TX["file"]]) == sha(path)


@check
def original_opens_the_original():
    """The texture without its reprojection: that file, reprojection off."""
    _, page = open_in_staged(applied / "model.glb")
    shown(page, applied / "model.glb")
    assert page[REPROJ] is False, f"reprojection {page[REPROJ]}"


@check
def reprojected_opens_the_reprojected():
    _, page = open_in_staged(applied / "post" / "reproject" / "model.glb")
    shown(page, applied / "post" / "reproject" / "model.glb")
    assert page[REPROJ] is True
    assert "Photo reprojected" in page[TX["info"]]


@check
def landmarks_restored():
    """landmarks=True saved by the reprojection comes back in its checkbox."""
    _, page = open_in_staged(applied / "post" / "reproject" / "model.glb")
    assert LANDMARKS in page, "the landmarks checkbox is not among the outputs of the reopening"
    assert value(page[LANDMARKS]) is True


@check
def skipped_reprojection_shown_as_skipped():
    """applied=False: History says it was not reprojected, and so does the Staged tab."""
    post = skipped / "post" / "reproject" / "model.glb"
    _, caption = row(scan(), post)
    assert "not reprojected" in caption, f"History caption {caption!r}"
    _, page = open_in_staged(post)
    shown(page, post)
    assert "not reprojected" in page[TX["info"]]
    _, page = open_in_staged(skipped / "model.glb")
    shown(page, skipped / "model.glb")


@check
def captions_differ():
    """Two results with the same model, seed and budget have different captions in History and in the catalogue."""
    captions = [r[2] for r in scan()["rows"]]
    assert len(set(captions)) == len(captions), f"same caption twice: {captions}"
    _, page = open_in_staged(twin_a / "model.glb")
    captions = [c for _, c in page[TX["items"]]]
    assert len(set(captions)) == len(captions), f"same caption twice: {captions}"


@check
def late_click_in_history():
    """A click sent on the list before a refresh that moved its picture: the result clicked, or nothing."""
    touch(twin_a / "model.glb", MINUTE + 30)
    touch(twin_b / "model.glb", MINUTE + 31)
    before = scan()
    event = select(*row(before, twin_a / "model.glb"))
    touch(twin_a / "model.glb", MINUTE + 32)             # now newer than its twin: the two swap places
    after = scan()
    assert row(after, twin_a / "model.glb")[0] != row(before, twin_a / "model.glb")[0]
    details = ui.call("select", after, event)
    got = details[CHOSEN]
    assert isinstance(got, dict) or (got is not None and str(twin_a) in str(got)), f"opens {got}"


@check
def late_click_in_the_catalogue():
    """The same in the texture phase's catalogue of the open job."""
    touch(twin_a / "model.glb", MINUTE + 30)
    touch(twin_b / "model.glb", MINUTE + 31)
    touch(twin_a / "meta.json", MINUTE + 30)
    touch(twin_b / "meta.json", MINUTE + 31)
    _, page = open_in_staged(twin_a / "model.glb")
    items = page[TX["items"]]
    i = next(i for i, (f, _) in enumerate(items) if f == str(twin_a))
    event = select(i, items[i][1])
    touch(twin_a / "meta.json", MINUTE + 32)             # the catalogue is ordered by meta.json
    _, page = open_in_staged(twin_a / "model.glb")
    pick = next(f for f in ui.fns("chosen") if TX["shown"] in f.outputs)
    got = pick.fn(page[TX["items"]], event).get(TX["shown"])
    assert got is None or got == str(twin_a), f"shows {got}, clicked {twin_a}"


check.done()
