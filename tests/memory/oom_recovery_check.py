"""Recovery after a failed job, on the CPU: who puts the weights back at rest when a model fails to load, to run or
to decode, and whether the next job in the same process is right.

python tests/memory/oom_recovery_check.py

No GPU is used (the GPU is hidden before torch is imported). Two parts:

1. shims/streaming_models.py: a streamed module whose second tensor fails to load (an out-of-memory error from the
   file read) must be left at rest: every streamed tensor on "meta", the tensors not in the file on the CPU,
   `loaded_on` None. The next `.to(device)` reads every weight again. The device is a "cuda" of
   torch's FakeTensorMode (shapes and devices without memory); the tensors come from a real weights file.
2. engine.Engine.generate / preprocess (normal mode) and stages.trellis2 (staged mode) on a fake pipeline that
   moves its models as the upstream low_vram pipeline does (`.to(device)` before use, `.cpu()` after, without
   try/finally). Job A fails at a given point (loading a model, sampling, decoding, export, background removal);
   then every model must be at rest, the decoder's low_vram flag reset, the timing wrappers removed; job B in the
   same process must give the same output and report as on a fresh engine.

Exit status 0 when every check passes.
"""
import contextlib
import os
import sys
import tempfile
from pathlib import Path

for _var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_var] = ""

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shims"))
sys.path.insert(0, str(ROOT))

import traceback  # noqa: E402
import types  # noqa: E402
import weakref  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

# the export libraries are only imported by Engine.generate for its timing wrappers: stubs where they are not built
for _name in ("cumesh", "cumesh.bvh", "cumesh.remeshing"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
import cumesh  # noqa: E402
if not hasattr(cumesh, "bvh"):
    cumesh.bvh = sys.modules["cumesh.bvh"]
    cumesh.remeshing = sys.modules["cumesh.remeshing"]
if not hasattr(cumesh.remeshing, "remesh_narrow_band_dc"):
    cumesh.remeshing.remesh_narrow_band_dc = lambda *a, **k: None

import engine  # noqa: E402
import streaming_models  # noqa: E402

FAILURES = []


def check(cond, what):
    print(("  ok    " if cond else "  FAIL  ") + what)
    if not cond:
        FAILURES.append(what)


def oom(where):
    return torch.OutOfMemoryError(f"injected out-of-memory error ({where})")


# ----------------------------------------------------------------------------- 1. streamed module

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(4, 3)
        self.b = torch.nn.Linear(3, 2)
        self.register_buffer("scale", torch.ones(2))                # in the file
        self.register_buffer("pos", torch.arange(5, dtype=torch.float32))   # computed at construction, not saved


class FakeOpen:
    """safe_open over the tensors of the real file (read beforehand: the fake device cannot hold real storage), onto
    the requested device; `fail_at`: the n-th tensor read fails."""
    data, reads, fail_at = {}, [], None

    def __init__(self, path, framework, device="cpu"):
        self.device = device

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(FakeOpen.data)

    def get_tensor(self, key):
        FakeOpen.reads.append(key)
        if FakeOpen.fail_at is not None and len(FakeOpen.reads) == FakeOpen.fail_at:
            raise oom(f"reading {key}")
        t = FakeOpen.data[key]
        return t.clone() if self.device == "cpu" else t.to(self.device)


REAL_SAFE_OPEN = streaming_models.safe_open


def move_resident_fake(self, device):
    """StreamedModule._move_resident without Module._apply, which cannot swap FakeTensor parameters: the same
    rule (every tensor that is not on "meta" and not on `device` goes to `device`), set slot by slot."""
    for mod in self.module.modules():
        for slots, is_param in ((mod._parameters, True), (mod._buffers, False)):
            for attr, t in list(slots.items()):
                if t is not None and not t.is_meta and t.device != device:
                    streaming_models._set(mod, attr, t.to(device), is_param)


def streamed_state(m):
    sm = m._streamed_module
    out = {}
    for key in sm.keys:
        owner, attr = streaming_models._owner(m, key)
        is_param = sm.keys[key][0]
        t = (owner._parameters if is_param else owner._buffers)[attr]
        out[key] = (t.device.type, tuple(t.shape), t.dtype, isinstance(t, torch.nn.Parameter), getattr(t, "requires_grad", None))
    return out


def at_rest(m, net_shapes):
    sm = m._streamed_module
    st = streamed_state(m)
    ok = all(dev == "meta" for dev, *_ in st.values())
    ok &= all(st[k][1] == net_shapes[k][0] and st[k][2] == net_shapes[k][1] for k in st)
    ok &= all(st[k][3] == sm.keys[k][0] for k in st)            # parameters stay parameters, buffers buffers
    ok &= all(st[k][4] is False for k in st if sm.keys[k][0])   # no gradient
    ok &= m.pos.device.type == "cpu"
    ok &= sm.loaded_on is None
    return ok


def streamed_module_checks():
    print("1. streamed module: the second tensor fails to load")
    from torch._subclasses.fake_tensor import FakeTensorMode
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        net = Net()
        weights = {k: v.clone() for k, v in net.state_dict().items() if k != "pos"}
        path = Path(d) / "net.safetensors"
        save_file(weights, str(path))
        FakeOpen.data = load_file(str(path))
        shapes = {k: (tuple(v.shape), v.dtype) for k, v in weights.items()}
        streaming_models.safe_open = FakeOpen
        saved_sync, saved_move = torch.cuda.synchronize, streaming_models.StreamedModule._move_resident
        torch.cuda.synchronize = lambda *a, **k: None
        streaming_models.StreamedModule._move_resident = move_resident_fake
        try:
            m = Net()
            m.requires_grad_(False)
            streaming_models.StreamedModule(m, path, "net")
            check(at_rest(m, shapes), "at rest after construction")
            dev = torch.device("cuda", 0)
            with FakeTensorMode(allow_non_fake_inputs=True):
                FakeOpen.reads, FakeOpen.fail_at = [], 2
                try:
                    m.to(dev)
                    check(False, "the injected error reaches the caller")
                except torch.OutOfMemoryError:
                    check(True, "the injected error reaches the caller")
                st = streamed_state(m)
                left = [k for k, v in st.items() if v[0] != "meta"]
                check(not left, f"no streamed tensor left on the device after the failed load (left: {left})")
                check(at_rest(m, shapes), "parameters, buffers and loaded_on at rest after the failed load")
                # job B: every weight read again, onto the device, then back to rest
                FakeOpen.reads, FakeOpen.fail_at = [], None
                m.to(dev)
                st = streamed_state(m)
                check(sorted(FakeOpen.reads) == sorted(weights), "job B reads every weight from the file")
                check(all(v[0] == "cuda" for v in st.values()) and m.pos.device.type == "cuda",
                      "job B: every tensor on the device")
                check(all(st[k][1] == shapes[k][0] and st[k][2] == shapes[k][1] for k in st),
                      "job B: shapes and dtypes of the file")
                check(m._streamed_module.loaded_on == dev, "job B: loaded_on is the device")
                y = m.b(m.a(torch.zeros(1, 4, device=dev))) * m.scale
                check(tuple(y.shape) == (1, 2) and y.device.type == "cuda", "job B: forward on the device")
                m.cpu()
                check(at_rest(m, shapes), "at rest after job B")
            # values: the same module, read onto the CPU's work path, equals the file
            FakeOpen.reads = []
            m._streamed_module._materialize(torch.device("cpu"))
            check(all(torch.equal(dict(m.named_parameters()).get(k, dict(m.named_buffers()).get(k)), v)
                      for k, v in weights.items()), "the values read are the file's")
            m._streamed_module._offload()
        finally:
            streaming_models.safe_open = REAL_SAFE_OPEN
            torch.cuda.synchronize = saved_sync
            streaming_models.StreamedModule._move_resident = saved_move


# ----------------------------------------------------------------------------- 2. engine and staged mode

DEVICE = torch.device("cuda", 0)    # only a label here: the fake models record where they are, the math is on the CPU
FAULT = {}                          # what job A breaks: {"load": name} / {"forward": name} / {"export": True}
SCRATCH = []                        # weak references to a tensor of every job's sampling frame


class Rec(torch.nn.Module):
    """A model that records whether it is on the device (as the pipeline moves it) and computes on the CPU."""

    def __init__(self, name, n=4):
        super().__init__()
        self.name = name
        g = torch.Generator().manual_seed(sum(name.encode()))
        self.w = torch.nn.Parameter(torch.randn(n, n, generator=g) / n, requires_grad=False)
        self.register_buffer("bias", torch.randn(n, generator=g))
        self.on = None
        self.low_vram = False

    def to(self, device, *a, **k):
        self.on = torch.device(device)
        if FAULT.get("load") == self.name:
            raise oom(f"loading {self.name}")       # the weights are partly on the device when it fails
        return self

    def cuda(self, device=None):
        return self.to(DEVICE)

    def cpu(self):
        self.on = None
        return self

    def forward(self, x):
        if self.on is None:
            raise RuntimeError(f"{self.name} used while at rest")
        if FAULT.get("forward") == self.name:
            raise oom(f"running {self.name}")
        return torch.tanh(x @ self.w + self.bias)


class Wrapper:
    """image_cond_model / rembg_model: a wrapper with to/cpu, as upstream."""

    def __init__(self, name):
        self.model = Rec(name)

    def to(self, device):
        self.model.to(device)

    def cuda(self):
        self.model.cuda()

    def cpu(self):
        self.model.cpu()

    def __call__(self, x):
        return self.model(x)


class Slat:
    def __init__(self, x):
        self.feats, self.coords = x, x.round()


class FakeMesh:
    def __init__(self, v):
        self.vertices, self.faces = v, torch.tensor([[0, 1, 2]])

    def fill_holes(self):
        pass


class FakePipe:
    """The calls of Trellis2ImageTo3DPipeline that the engine and the staged shape use, with its low_vram pattern
    (model.to(device) before use, model.cpu() after, no try/finally)."""
    MODELS = ("sparse_structure_flow_model", "sparse_structure_decoder", "shape_slat_flow_model_512",
              "shape_slat_decoder", "tex_slat_flow_model_512", "tex_slat_decoder")

    def __init__(self):
        self.low_vram = True
        self.device = DEVICE
        self.models = {n: Rec(n) for n in self.MODELS}
        self.image_cond_model = Wrapper("image_cond_model")
        self.rembg_model = Wrapper("rembg_model")
        self.pbr_attr_layout = {}

    def _use(self, model, x):
        if self.low_vram:
            model.to(self.device)
        y = model(x)
        if self.low_vram:
            model.cpu()
        return y

    def preprocess_image(self, image):
        x = torch.as_tensor(np.asarray(image, dtype=np.float32)[:1, :4]).reshape(1, 4)
        if self.low_vram:
            self.rembg_model.to(self.device)
        y = self.rembg_model(x)
        if self.low_vram:
            self.rembg_model.cpu()
        return y

    def get_cond(self, images, res):
        x = images[0]
        if self.low_vram:
            self.image_cond_model.to(self.device)
        c = self.image_cond_model(x)
        if self.low_vram:
            self.image_cond_model.cpu()
        return {"cond": c, "neg_cond": torch.zeros_like(c)}

    def sample_sparse_structure(self, cond, res, n, sampler):
        x = torch.randn(1, 4) + cond["cond"]
        for _ in range(sampler["steps"]):
            x = self._use(self.models["sparse_structure_flow_model"], x)
        return self._use(self.models["sparse_structure_decoder"], x)

    def sample_shape_slat(self, cond, model, coords, sampler):
        x = torch.randn(1, 4) + coords
        for _ in range(sampler["steps"]):
            x = self._use(model, x)
        return Slat(x)

    def decode_shape_slat(self, slat, res):
        dec = self.models["shape_slat_decoder"]
        if self.low_vram:
            dec.to(self.device)
            dec.low_vram = True
        v = dec(slat.feats)
        if self.low_vram:
            dec.cpu()
            dec.low_vram = False
        return [FakeMesh(v.reshape(-1, 1).repeat(1, 3)[:3])], None

    def sample_tex_slat(self, cond, model, slat, sampler):
        x = torch.randn(1, 4) + slat.feats
        for _ in range(sampler["steps"]):
            x = self._use(model, x)
        return x

    def decode_tex_slat(self, tex_slat, subs):
        return self._use(self.models["tex_slat_decoder"], tex_slat)

    def run(self, image, seed, preprocess_image, pipeline_type, sparse_structure_sampler_params,
            shape_slat_sampler_params, tex_slat_sampler_params):
        torch.manual_seed(seed)
        scratch = torch.zeros(64)                   # stands for the job's activations on the GPU
        SCRATCH.append(weakref.ref(scratch))
        cond = self.get_cond([image], 512)
        coords = self.sample_sparse_structure(cond, 32, 1, sparse_structure_sampler_params)
        slat = self.sample_shape_slat(cond, self.models["shape_slat_flow_model_512"], coords, shape_slat_sampler_params)
        meshes, _ = self.decode_shape_slat(slat, 512)
        tex = self.sample_tex_slat(cond, self.models["tex_slat_flow_model_512"], slat, tex_slat_sampler_params)
        meshes[0].attrs = self.decode_tex_slat(tex, None)
        return meshes

    def all_models(self):
        return list(self.models.values()) + [self.image_cond_model.model, self.rembg_model.model]


def fake_engine():
    eng = engine.Engine.__new__(engine.Engine)
    eng.pipe = FakePipe()
    eng.pipelines, eng.stream, eng.profile = ["512"], False, "low-vram"
    eng.rembg, eng.rembg_dtype, eng.verbose, eng.gpu_limit_gib = "birefnet", "fp16", False, None

    def export_glb(hold, output, **kw):
        if FAULT.get("export"):
            raise oom("export")
        mesh = hold.pop()
        np.save(Path(output).with_suffix(".npy"),
                torch.cat([mesh.vertices.flatten(), mesh.attrs.flatten()]).numpy())
        Path(output).write_bytes(b"glb")
        return True, True, False, "gpu", "cpu", "cumesh", False
    eng.export_glb = export_glb
    return eng


def engine_job(eng, out, seed):
    image = eng.preprocess(np.full((4, 4), seed, dtype=np.float32))
    report = eng.generate(image, out / "model.glb", pipeline="512", seed=seed, steps=3, preprocessed=True)
    return np.load(out / "model.npy"), report


def rest_problems(pipe):
    out = [m.name for m in pipe.all_models() if m.on is not None]
    if pipe.models["shape_slat_decoder"].low_vram:
        out.append("shape_slat_decoder.low_vram")
    return out


def wrapped(eng, saved):
    now = (eng.pipe.decode_shape_slat, eng.pipe.decode_tex_slat, cumesh.remeshing.remesh_narrow_band_dc)
    return [n for n, a, b in zip(("decode_shape_slat", "decode_tex_slat", "remesh_narrow_band_dc"), now, saved) if a != b]


ENGINE_FAULTS = [
    ("preprocess", {"forward": "rembg_model"}),
    ("load image_cond_model", {"load": "image_cond_model"}),
    ("load sparse_structure_flow_model", {"load": "sparse_structure_flow_model"}),
    ("sampling (sparse structure flow)", {"forward": "sparse_structure_flow_model"}),
    ("sampling (shape flow)", {"forward": "shape_slat_flow_model_512"}),
    ("decoding (shape decoder)", {"forward": "shape_slat_decoder"}),
    ("load tex_slat_decoder", {"load": "tex_slat_decoder"}),
    ("export", {"export": True}),
]


def report_core(r):
    return r["params"], [row["stage"] for row in r["stages"]], [p["phase"] for p in r["phases"]]


def engine_checks(tmp):
    print("2. normal mode (Engine.preprocess / generate): job A fails, job B in the same process")
    saved = (torch.cuda.get_device_name, engine.attention_backends)
    torch.cuda.get_device_name = lambda *a, **k: "cpu (test)"
    engine.attention_backends = lambda: {"dense": "test", "sparse": "test"}
    try:
        FAULT.clear()
        ref_out, ref_report = engine_job(fake_engine(), Path(tempfile.mkdtemp(dir=tmp)), seed=7)
        for label, fault in ENGINE_FAULTS:
            print(f" job A fails at {label}")
            eng = fake_engine()
            originals = (eng.pipe.decode_shape_slat, eng.pipe.decode_tex_slat, cumesh.remeshing.remesh_narrow_band_dc)
            FAULT.clear()
            FAULT.update(fault)
            SCRATCH.clear()
            try:
                engine_job(eng, Path(tempfile.mkdtemp(dir=tmp)), seed=3)
                check(False, "job A raises")
            except torch.OutOfMemoryError as e:
                # the caller still holds the exception (the web UI formats it): the job's tensors must be gone
                if SCRATCH:
                    check(SCRATCH[-1]() is None, "the failed job's tensors are freed while the exception is held")
                text = "".join(traceback.format_exception(e))
                check("injected out-of-memory error" in text and "oom_recovery_check.py" in text,
                      "the traceback keeps the message and the failing lines")
            FAULT.clear()
            left = rest_problems(eng.pipe)
            check(not left, f"every model at rest after job A (left: {left})")
            check(not wrapped(eng, originals), "timing wrappers removed after job A")
            out, report = engine_job(eng, Path(tempfile.mkdtemp(dir=tmp)), seed=7)
            check(np.array_equal(out, ref_out), "job B: same output as on a fresh engine")
            check(report_core(report) == report_core(ref_report), "job B: same parameters and stages in the report")
            check(not rest_problems(eng.pipe), "every model at rest after job B")
    finally:
        torch.cuda.get_device_name, engine.attention_backends = saved


class Ctx:
    def stage(self, name):
        return contextlib.nullcontext()

    def progress(self, *a):
        pass


class FakeRuntime:
    def __init__(self, eng):
        self.eng = eng

    def engine(self, pipelines=None):
        return self.eng

    def current_engine(self):
        return self.eng


STAGED_FAULTS = [
    ("load image_cond_model", {"load": "image_cond_model"}),
    ("sampling (shape flow)", {"forward": "shape_slat_flow_model_512"}),
    ("decoding (shape decoder)", {"forward": "shape_slat_decoder"}),
    ("load shape_slat_decoder", {"load": "shape_slat_decoder"}),
]


def staged_checks():
    print("3. staged mode (stages.trellis2.Trellis2Shape): job A fails, job B in the same process")
    from stages.registry import ShapeParams
    from stages.trellis2 import Trellis2Shape

    def shape_job(eng, seed):
        res = Trellis2Shape(FakeRuntime(eng), "512").generate(torch.full((1, 4), float(seed)), ShapeParams(seed=seed),
                                                              Ctx())
        return np.asarray(res.mesh.vertices), res.state["feats"]

    FAULT.clear()
    ref_v, ref_feats = shape_job(fake_engine(), 7)
    for label, fault in STAGED_FAULTS:
        print(f" job A fails at {label}")
        eng = fake_engine()
        FAULT.clear()
        FAULT.update(fault)
        try:
            shape_job(eng, 3)
            check(False, "job A raises")
        except torch.OutOfMemoryError:
            pass
        FAULT.clear()
        left = rest_problems(eng.pipe)
        check(not left, f"every model at rest after job A (left: {left})")
        v, feats = shape_job(eng, 7)
        check(np.array_equal(v, ref_v) and torch.equal(feats, ref_feats), "job B: same shape and state as on a fresh engine")
        check(not rest_problems(eng.pipe), "every model at rest after job B")


def main():
    streamed_module_checks()
    with tempfile.TemporaryDirectory() as tmp:
        engine_checks(tmp)
    staged_checks()
    print(f"\n{'FAILED: ' + str(len(FAILURES)) + ' check(s)' if FAILURES else 'all checks passed'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
