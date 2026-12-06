"""Recovery after a failed job on the GPU: live memory before the first job and after each recovery, and the next
job's GLB.

python tests/memory/oom_recovery_gpu.py IMAGE OUT_DIR [--pipeline 512] [--faults load,sampling,decode,export]

One engine (weight streaming, the normal mode's settings), in one process:
  1. memory after loading, before the first job;
  2. job R (seed 42) succeeds: the reference GLB;
  3. for each fault, a job that fails with an injected out-of-memory error:
       load      the shape flow model's 2nd tensor read from its weights file fails (half materialized);
       sampling  the shape flow model fails at its 3rd forward pass (weights and activations on the GPU);
       decode    the shape decoder fails on entry (its weights on the GPU, the shape latent alive);
       export    o_voxel's to_glb fails on entry (the decoded mesh alive);
     memory is recorded while the exception is still held (as the web UI holds it while formatting the error)
     and after it is dropped; with every streamed model's state (loaded_on, tensors left off "meta");
  4. job B (seed 42) succeeds: its GLB must be R's (same process, same inputs).
The tree imported is this file's checkout (engine.py, shims/); TRELLIS.2 comes from the environment.
Writes OUT_DIR/result.json and the GLBs. Exit status 0 when, after every recovery, no streamed tensor is left on
the GPU and B's GLB equals R's."""
import argparse
import functools
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shims"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

GIB = 2 ** 30


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def streamed(eng):
    """Every streamed module of the engine: name -> (loaded_on, tensors not on "meta", their GiB)."""
    pipe = eng.pipe
    mods = dict(pipe.models)
    mods["image_cond_model"] = pipe.image_cond_model.model
    mods["rembg_model"] = pipe.rembg_model.model
    out = {}
    for name, m in mods.items():
        sm = getattr(m, "_streamed_module", None)
        if sm is None:
            continue
        n, b = 0, 0
        for key, (is_param, _) in sm.keys.items():
            import streaming_models
            owner, attr = streaming_models._owner(m, key)
            t = (owner._parameters if is_param else owner._buffers)[attr]
            if not t.is_meta:
                n += 1
                b += t.numel() * t.element_size()
        out[name] = {"loaded_on": str(sm.loaded_on) if sm.loaded_on is not None else None,
                     "tensors_off_meta": n, "gib_off_meta": round(b / GIB, 3)}
    return out


def snapshot(eng, label):
    import engine
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    st = streamed(eng)
    row = {"label": label,
           "allocated_gib": round(torch.cuda.memory_allocated() / GIB, 3),
           "reserved_gib": round(torch.cuda.memory_reserved() / GIB, 3),
           "device_used_gib": round((total - free) / GIB, 3),
           "rss_gib": round(engine.rss_now_gib(), 3),
           "streamed_left": {k: v for k, v in st.items() if v["loaded_on"] or v["tensors_off_meta"]}}
    print(f"[mem] {label}: alloc {row['allocated_gib']} reserved {row['reserved_gib']} device {row['device_used_gib']} "
          f"rss {row['rss_gib']} left {row['streamed_left']}", flush=True)
    return row


class Fault:
    """Install one injected out-of-memory error; `remove()` undoes it."""

    def __init__(self, eng, kind):
        import streaming_models
        self.undo = []
        pipe = eng.pipe
        flow_key = next(k for k in ("shape_slat_flow_model_512", "shape_slat_flow_model_1024") if k in pipe.models)
        if kind == "load":
            real = streaming_models.safe_open
            target = os.path.basename(pipe.models[flow_key]._streamed_module.file)
            reads = []

            class FailingOpen:
                def __init__(self, path, framework, device="cpu"):
                    self.ctx, self.path = real(path, framework=framework, device=device), path

                def __enter__(self):
                    self.f = self.ctx.__enter__()
                    return self

                def __exit__(self, *exc):
                    return self.ctx.__exit__(*exc)

                def keys(self):
                    return self.f.keys()

                def get_tensor(self, key):
                    if os.path.basename(self.path) == target:
                        reads.append(key)
                        if len(reads) == 2:
                            raise torch.OutOfMemoryError(f"injected: reading {key} of {target}")
                    return self.f.get_tensor(key)
            streaming_models.safe_open = FailingOpen
            self.undo.append(lambda: setattr(streaming_models, "safe_open", real))
        elif kind in ("sampling", "decode"):
            model = pipe.models[flow_key if kind == "sampling" else "shape_slat_decoder"]
            orig = model.forward
            calls = []

            def forward(*a, **k):
                calls.append(1)
                if len(calls) == (3 if kind == "sampling" else 1):
                    raise torch.OutOfMemoryError(f"injected: {kind} call {len(calls)}")
                return orig(*a, **k)
            model.forward = forward
            self.undo.append(lambda: model.__dict__.pop("forward", None))
        elif kind == "export":
            import o_voxel
            orig = o_voxel.postprocess.to_glb

            @functools.wraps(orig)          # the engine reads to_glb's signature for its options
            def to_glb(*a, **k):
                raise torch.OutOfMemoryError("injected: export")
            o_voxel.postprocess.to_glb = to_glb
            self.undo.append(lambda: setattr(o_voxel.postprocess, "to_glb", orig))
        else:
            raise ValueError(kind)

    def remove(self):
        for f in self.undo:
            f()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--pipeline", default="512")
    ap.add_argument("--faults", default="load,sampling,decode,export")
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import engine
    import streaming_models
    assert Path(engine.__file__).resolve().parent == ROOT, engine.__file__
    assert Path(streaming_models.__file__).resolve().parent == ROOT / "shims", streaming_models.__file__
    result = {"tree": str(ROOT), "pipeline": args.pipeline, "image": Path(args.image).name,
              "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": [], "faults": {}}

    def save():
        (out / "result.json").write_text(json.dumps(result, indent=1))

    t0 = time.time()
    eng = engine.Engine(pipelines=[args.pipeline], session=out / "session", verbose=False)
    print(f"engine ready in {time.time() - t0:.0f} s", flush=True)
    torch.cuda.reset_peak_memory_stats()
    result["rows"].append(snapshot(eng, "before the first job"))

    def job(name, seed):
        t = time.time()
        rep = eng.generate(args.image, out / f"{name}.glb", pipeline=args.pipeline, seed=seed, steps=args.steps)
        return {"seconds": round(time.time() - t, 1), "md5": md5(out / f"{name}.glb"), "glb_bytes": rep["glb_bytes"]}

    result["R"] = job("R", 42)
    result["rows"].append(snapshot(eng, "after job R"))
    save()
    ok = True
    for kind in [k for k in args.faults.split(",") if k]:
        fault = Fault(eng, kind)
        t = time.time()
        try:
            job(f"A_{kind}", 7)
            result["faults"][kind] = {"raised": False}
            ok = False
        except torch.OutOfMemoryError as e:
            held = snapshot(eng, f"{kind}: after the failure, exception held")
            msg = traceback.format_exception_only(e)[-1].strip()
            del e
            fault.remove()
            fault = None
            dropped = snapshot(eng, f"{kind}: after the failure, exception dropped")
            result["rows"] += [held, dropped]
            result["faults"][kind] = {"raised": True, "error": msg, "seconds": round(time.time() - t, 1),
                                      "streamed_left": dropped["streamed_left"]}
            ok &= not held["streamed_left"] and not dropped["streamed_left"]
        finally:
            if fault is not None:
                fault.remove()
        save()
    result["B"] = job("B", 42)
    result["rows"].append(snapshot(eng, "after job B"))
    result["B_equals_R"] = result["B"]["md5"] == result["R"]["md5"]
    ok &= result["B_equals_R"]
    result["ok"] = bool(ok)
    save()
    print(json.dumps({k: result[k] for k in ("R", "B", "B_equals_R", "ok")}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
