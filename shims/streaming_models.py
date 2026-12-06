"""Weight streaming for integrated / low-memory GPUs: one model at a time, straight into GPU memory.

On an APU the CPU and GPU share RAM: TRELLIS.2's low_vram mode keeps every weight in RAM and makes a
second copy in GPU memory while a model runs. Here, at rest, the tensors that come from the weights
file live on the "meta" device (zero memory); `.to(cuda)` reads them from the .safetensors file
directly onto the GPU (from the page cache after the first use) and `.cpu()` frees them. In low_vram
mode the pipeline already calls `.to(device)` before using a model and `.cpu()` after.

Faithful to the original loading (`load_state_dict(load_file(...), strict=False)`):
- only keys present both in the module and in the file are streamed, cast to the module's dtype;
- tensors not in the file (buffers computed at construction, e.g. pos_emb/rope_phases, or
  parameters that are not saved) stay resident and follow `.to()` as before.
"""
import time

import torch
from safetensors import safe_open

STATS = []  # (name, seconds, GiB) for every materialization


def _owner(module, key):
    *path, attr = key.split(".")
    for p in path:
        module = getattr(module, p)
    return module, attr


def _set(owner, attr, tensor, is_param):
    if is_param:
        owner._parameters[attr] = torch.nn.Parameter(tensor, requires_grad=False)
    else:
        owner._buffers[attr] = tensor


class StreamedModule:
    """Attach streaming to an nn.Module (its weights are dropped and re-read from `weights_file`)."""

    def __init__(self, module, weights_file, name):
        self.module, self.file, self.name = module, str(weights_file), name
        with safe_open(self.file, framework="pt") as f:
            file_keys = set(f.keys())
        params = dict(module.named_parameters())
        buffers = dict(module.named_buffers())
        self.keys = {}  # key -> (is_param, dtype)
        for key, t in list(params.items()) + list(buffers.items()):
            if key in file_keys:
                self.keys[key] = (key in params, t.dtype)
        self.resident_keys = sorted((set(params) | set(buffers)) - set(self.keys))
        self.streamed_bytes = sum(t.numel() * t.element_size()
                                  for k, t in list(params.items()) + list(buffers.items()) if k in self.keys)
        self.loaded_on = None
        self._offload()
        module._streamed_module = self
        self._orig_to = module.to
        module.to = self._to
        module.cuda = lambda device=None: self._to(torch.device("cuda" if device is None else device))
        module.cpu = lambda: self._to(torch.device("cpu"))

    def _offload(self):
        for key, (is_param, dtype) in self.keys.items():
            owner, attr = _owner(self.module, key)
            cur = (owner._parameters if is_param else owner._buffers)[attr]
            _set(owner, attr, torch.empty(cur.shape, dtype=dtype, device="meta"), is_param)
        self.loaded_on = None

    def release(self, prefix):
        """Free the streamed weights under `prefix` (e.g. "blocks.0.") while the module is in use, once
        a forward pass no longer needs them; the next `.to(device)` reads every weight again."""
        for key, (is_param, dtype) in self.keys.items():
            if key.startswith(prefix):
                owner, attr = _owner(self.module, key)
                cur = (owner._parameters if is_param else owner._buffers)[attr]
                if not cur.is_meta:
                    _set(owner, attr, torch.empty(cur.shape, dtype=dtype, device="meta"), is_param)
                    self.loaded_on = None

    def _materialize(self, device):
        t0 = time.perf_counter()
        with safe_open(self.file, framework="pt", device=str(device)) as f:
            for key, (is_param, dtype) in self.keys.items():
                owner, attr = _owner(self.module, key)
                _set(owner, attr, f.get_tensor(key).to(dtype), is_param)
        if device.type == "cuda":
            torch.cuda.synchronize()
        STATS.append((self.name, round(time.perf_counter() - t0, 2), round(self.streamed_bytes / 2**30, 2)))
        self.loaded_on = device

    def _move_resident(self, device):
        self.module._apply(lambda t: t if t.is_meta or t.device == device else t.to(device))

    def _to(self, *args, **kwargs):
        device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is not None:
            raise NotImplementedError(f"{self.name}: dtype changes are not supported while streaming")
        if device is None:
            return self.module
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type == "cpu":
            # end of use: free the streamed weights (no copy back to RAM), move the rest
            self._offload()
            self._move_resident(device)
        else:
            try:
                if self.loaded_on != device:
                    self._materialize(device)
                self._move_resident(device)
            except BaseException:
                # a failed load (e.g. out of memory at the n-th tensor) leaves the module at rest, not half on the
                # device: the tensors already read are freed, the next .to(device) reads every weight again
                self._offload()
                self._move_resident(torch.device("cpu"))
                raise
        return self.module


_INIT_FUNCS = ("uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_", "eye_", "dirac_",
               "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_",
               "sparse_")


class no_init_weights:
    """Skip random initialization during construction (the weights come from the file)."""

    def __enter__(self):
        self.saved = {n: getattr(torch.nn.init, n) for n in _INIT_FUNCS if hasattr(torch.nn.init, n)}
        for n in self.saved:
            setattr(torch.nn.init, n, lambda tensor, *a, **k: tensor)

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            setattr(torch.nn.init, n, f)


def construct_streamed(path, models_module, fallback):
    """Build a TRELLIS.2 model without initialization and without loading its weights into RAM.

    Equivalent to `models.from_pretrained(path)` when every module parameter is in the weights file
    (buffers computed at construction stay valid because they do not go through torch.nn.init).
    If a parameter were missing from the file its value would depend on initialization: in that case
    fall back to the original loader (`fallback`) and attach streaming afterwards.
    """
    import json
    import os
    with open(f"{path}.json") as f:
        config = json.load(f)
    with no_init_weights():
        module = getattr(models_module, config["name"])(**config["args"])
    sm = StreamedModule(module, f"{path}.safetensors", os.path.basename(path))
    params = {k for k, _ in module.named_parameters()}
    missing_params = sorted(params & set(sm.resident_keys))
    if missing_params:
        print(f"[stream] {os.path.basename(path)}: parameters not in file {missing_params[:5]}... "
              "-> original loader")
        module = fallback(path)
        StreamedModule(module, f"{path}.safetensors", os.path.basename(path))
    return module
