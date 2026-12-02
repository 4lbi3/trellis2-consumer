"""CPU check of what the web UI asks to download: app.run_needs + downloads_ui.Models on a cache of sparse files with
the real sizes (no weights, no network). The whole web UI environment is imported; no GPU is used.

Usage: source env.sh; python tests/downloads/ui_check.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
tmp = tempfile.TemporaryDirectory()
os.environ.update(HF_HOME=tmp.name, HF_HUB_OFFLINE="1", HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1",
                  GRADIO_ANALYTICS_ENABLED="False")
for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_CACHE", "TRIPOSG_WEIGHTS"):
    os.environ.pop(name, None)

import app
import model_weights as mw
from downloads_ui import Models
from stages.registry import Registry, discover
from stages.trellis2 import tex_pipelines

mw.ROOT = Path(tmp.name)                  # Pixal3D's folder too
models = Models(discover(Registry()))


def put(keys):
    for key in keys:
        for name, size, _ in mw.ITEMS[key].files:
            path = mw.ITEMS[key].path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(size)
            if name == "pipeline.json":   # read by engine.available_pipelines()
                config = {"args": {"models": {k: i.files[1][0][:-len(".safetensors")] for k, i in mw.CKPTS.items()}}}
                path.write_text(json.dumps(config).ljust(size))


def asked(pipeline):
    plan = models.plan(app.run_needs(models.registry, pipeline))
    return {i.key for i in plan.missing} if plan else set()


for p in app.PIPELINE_HELP:               # from an empty disk a pipeline asks for itself, shared files once
    assert asked(p) == set(mw.pipeline_keys(p)), p

# only the 512 pipeline on disk, TripoSG chosen in Generate: its texture runs at 1024 by default
put(mw.pipeline_keys("512"))
assert not asked("512") and tex_pipelines(512) and not tex_pipelines(1024)
part = {"trellis2_shape_1024", "trellis2_tex_1024"}
assert asked("model:triposg") == part | {"triposg", "trellis2_shape_enc"}, asked("model:triposg")
put(["triposg", "trellis2_shape_enc"])    # and with TripoSG and the encoder there, only the 1024 part
assert asked("model:triposg") == part, asked("model:triposg")
# Staged's texture phase follows the option chosen there
texture = [("texture", "trellis2_mesh")]
assert models.plan(texture, {"trellis2_mesh": {"resolution": 512}}) is None
assert {i.key for i in models.plan(texture, {"trellis2_mesh": {"resolution": 1024}}).missing} == part
# after the download the texturer's own check passes: the run does not stop there
put(part)
assert not asked("model:triposg") and tex_pipelines(1024)
print("ui_check: ok")
