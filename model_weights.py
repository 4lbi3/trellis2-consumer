"""The weights every model needs, as data (real sizes, pinned revisions, licenses), what is missing on this machine,
and the one function that downloads them (web UI and download_models.py).

No torch and no model code here: plan() is cheap (file sizes only, no network) and can run at every click.
The sizes and SHA-256 were read from the pinned Hugging Face repositories; Pixal3D's converted files were measured.

fetch() runs `python model_weights.py <keys>` as a child process. Only the child is online (HF_HUB_OFFLINE=0), so the
app stays offline; cancelling ends the child, and the memory of Pixal3D's conversion is freed with it. Files already
there are kept and partial ones are resumed. The Hugging Face token is read by huggingface_hub itself, only in the
child: this module never reads, prints or stores it.
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from download_models import EXCLUDED, PINS, PIPELINES
from models.pixal3d import weights as pixal3d_weights     # constants; it imports torch only inside its functions

ROOT = Path(__file__).resolve().parent
MARGIN = 500_000_000                      # bytes left free on each disk after the download
TRELLIS, IMAGE_LARGE = "microsoft/TRELLIS.2-4B", "microsoft/TRELLIS-image-large"
DINO, BIREFNET, TRIPOSG = "facebook/dinov3-vitl16-pretrain-lvd1689m", "ZhengPeng7/BiRefNet", "VAST-AI/TripoSG"


class DownloadError(Exception):
    """kind: "gated" | "network" | "disk" | "cancelled" | "busy" | "other"; the message is fit to show."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Progress:
    phase: str                            # "download" | "convert" | "check"
    item: str                             # Item.name
    done_bytes: int                       # of total_bytes, files already there when fetch() started excluded
    total_bytes: int                      # fixed from the start; conversions do not count
    text: str = ""


def hub_cache():
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return -1


def discard(path):
    """Remove a damaged file of the Hugging Face cache: the snapshot's entry and the blob it points to. Left in place, the
    blob would be handed back by the next download as it is, with no request to the server."""
    blob = os.path.realpath(path)
    for p in (path, blob):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def _disk(path):
    """(device id, free bytes) of the disk that holds `path` or will hold it."""
    p = Path(path).absolute()
    while not p.exists():
        p = p.parent
    return os.stat(p).st_dev, shutil.disk_usage(p).free


# ----------------------------------------------------------------------------- items

@dataclass(frozen=True)
class Item:
    """Files of one pinned Hugging Face repository, kept in the Hugging Face cache as they are."""
    key: str
    name: str
    repo: str
    files: tuple                          # ((path in the repository, bytes, SHA-256 of a large file or ""), ...)
    license: str
    gated: bool = False

    @property
    def revision(self):
        return PINS[self.repo]

    @property
    def source(self):
        return f"{self.repo}@{self.revision}"

    @property
    def gate_url(self):
        return f"https://huggingface.co/{self.repo}" if self.gated else ""

    @property
    def gate_help(self):
        """What to do to get a gated item ("" when it is not gated); fit to show before and after a failed download."""
        if not self.gated:
            return ""
        return (f"{self.name} needs your own access. 1. Log in to huggingface.co, open {self.gate_url}, fill in the form "
                f"and accept the {self.license}; wait until the page says that access was granted. 2. On this machine, "
                "in the project's environment, run `hf auth login` with an access token of the same account (it can be "
                "read-only). 3. Start again.")

    @property
    def total_bytes(self):
        return sum(size for _, size, _ in self.files)

    @property
    def download_bytes(self):
        """Still to download (what is there, partial files included, is subtracted)."""
        return max(0, self.total_bytes - self.fetched_bytes())

    @property
    def disk_bytes(self):
        """Kept on disk once complete."""
        return self.total_bytes

    @property
    def peak_bytes(self):
        """Most disk space in use at once while fetching from zero."""
        return self.total_bytes

    @property
    def location(self):
        return hub_cache()

    def required_bytes(self):
        """(more bytes the disk needs at the peak, more bytes it holds at the end), from the state it is in now."""
        return self.download_bytes, self.download_bytes

    def _folder(self):
        return hub_cache() / f"models--{self.repo.replace('/', '--')}"

    def path(self, name):
        return self._folder() / "snapshots" / self.revision / name

    def present(self):
        return all(_size(self.path(name)) == size for name, size, _ in self.files)

    def fetched_bytes(self):
        done = 0
        for name, size, sha in self.files:
            local = _size(self.path(name))
            if local == size:
                done += size
            elif sha and local < 0:       # a large file's blob is named by its SHA-256 (one of the wrong size is
                                          # fetched again from zero)
                blob = self._folder() / "blobs" / sha
                done += min(size, max(_size(blob), _size(f"{blob}.incomplete"), 0))
        return done

    def fetch(self, report):
        """Each file not there with its size. One there with another size (truncated, damaged) is removed first and
        fetched again; every file is checked against its size at the end, a large one also against its SHA-256."""
        from huggingface_hub import hf_hub_download
        for name, size, sha in self.files:
            if _size(self.path(name)) == size:
                continue
            report("download", self, name)
            for force in (False, True):
                if os.path.lexists(self.path(name)):
                    discard(self.path(name))
                # force: a blob of the same name left elsewhere in the cache would be handed back again
                path = hf_hub_download(self.repo, name, revision=self.revision, force_download=force)
                if _size(path) == size:
                    break
                got = _size(path)
                discard(path)
                if force:
                    raise DownloadError("other", f"{name} arrived with {got} bytes instead of {size} and was removed: "
                                                 "try again")
            if sha:
                report("check", self, name)
                if pixal3d_weights.sha256(path) != sha:
                    discard(path)
                    raise DownloadError("other", f"{name} arrived damaged (SHA-256) and was removed: try again")


@dataclass(frozen=True)
class TripoSGItem(Item):
    def present(self):                    # TRIPOSG_WEIGHTS may name a local folder instead of the snapshot
        if os.environ.get("TRIPOSG_WEIGHTS"):
            from stages.triposg import weights_dir
            return weights_dir() is not None
        return super().present()


@dataclass(frozen=True)
class Pixal3DItem(Item):
    """Pixal3D's flows, MoGe-2 and NAF, converted into cache/pixal3d/<revision>/ (models/pixal3d/weights.py)."""
    @property
    def revision(self):
        return pixal3d_weights.REVISION

    @property
    def location(self):
        return ROOT / "cache" / "pixal3d" / self.revision

    @property
    def disk_bytes(self):
        return sum(kept for _, _, kept in pixal3d_weights.steps())

    @property
    def peak_bytes(self):
        return self._simulate(pixal3d_weights.steps())[0]

    def present(self):
        return pixal3d_weights.complete(self.location)

    @property
    def total_bytes(self):
        return sum(size for _, size, _ in pixal3d_weights.steps())

    def fetched_bytes(self):
        return sum(size if done else min(size, pixal3d_weights.partial_bytes(self.location, name))
                   for name, done, size, _ in pixal3d_weights.progress(self.location))

    @staticmethod
    def _simulate(steps):
        """(peak, end) bytes of downloading and converting the steps one after the other."""
        held = peak = 0
        for _, size, kept in steps:
            peak = max(peak, held + size + kept)
            held += kept
        return peak, held

    def required_bytes(self):
        todo = [(name, size, kept) for name, done, size, kept in pixal3d_weights.progress(self.location) if not done]
        peak, end = self._simulate(todo)
        partial = sum(min(size, pixal3d_weights.partial_bytes(self.location, name)) for name, size, _ in todo)
        return max(0, peak - partial), max(0, end - partial)

    def fetch(self, report):
        pixal3d_weights.download(self.location, report=lambda phase, name: report(phase, self, name))


def _ckpt(key, name, path, config, size, sha, repo=TRELLIS):
    return Item(key, name, repo, ((f"ckpts/{path}.json", config, ""), (f"ckpts/{path}.safetensors", size, sha)),
                "MIT")


# keys of pipeline.json's models -> checkpoint: the same names as EXCLUDED (download_models.py)
CKPTS = {
    "sparse_structure_flow_model": _ckpt(
        "trellis2_ss_flow", "TRELLIS.2 structure model", "ss_flow_img_dit_1_3B_64_bf16", 467, 2584426920,
        "ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6"),
    "shape_slat_decoder": _ckpt(
        "trellis2_shape_dec", "TRELLIS.2 shape decoder", "shape_dec_next_dc_f16c32_fp16", 678, 948490494,
        "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581"),
    "shape_slat_flow_model_512": _ckpt(
        "trellis2_shape_512", "TRELLIS.2 shape model 512", "slat_flow_img2shape_dit_1_3B_512_bf16", 458, 2584574424,
        "ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f"),
    "shape_slat_flow_model_1024": _ckpt(
        "trellis2_shape_1024", "TRELLIS.2 shape model 1024", "slat_flow_img2shape_dit_1_3B_1024_bf16", 458, 2584574424,
        "07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd"),
    "tex_slat_decoder": _ckpt(
        "trellis2_tex_dec", "TRELLIS.2 texture decoder", "tex_dec_next_dc_f16c32_fp16", 705, 948458812,
        "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c"),
    "tex_slat_flow_model_512": _ckpt(
        "trellis2_tex_512", "TRELLIS.2 texture model 512", "slat_flow_imgshape2tex_dit_1_3B_512_bf16", 458, 2584672728,
        "8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d"),
    "tex_slat_flow_model_1024": _ckpt(
        "trellis2_tex_1024", "TRELLIS.2 texture model 1024", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16", 458,
        2584672728, "580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686"),
}
_OTHERS = (
    _ckpt("trellis2_shape_enc", "TRELLIS.2 shape encoder", "shape_enc_next_dc_f16c32_fp16", 653, 708797208,
          "f37c5ff5b983b68e9946060000f09bc131f3e84318a2c8b7430a81e4b4636c41"),
    Item("trellis2_config", "TRELLIS.2 configuration", TRELLIS, (("pipeline.json", 4186, ""),), "MIT"),
    _ckpt("trellis_ss_dec", "TRELLIS structure decoder", "ss_dec_conv3d_16l8_fp16", 245, 147591972,
          "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a", repo=IMAGE_LARGE),
    Item("dinov3", "DINOv3 image encoder", DINO, (
        ("LICENSE.md", 7503, ""), ("README.md", 14520, ""), ("config.json", 745, ""),
        ("preprocessor_config.json", 585, ""),
        ("model.safetensors", 1212559808, "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179")),
        "DINOv3 License", gated=True),
    Item("birefnet", "BiRefNet background removal", BIREFNET, (
        ("BiRefNet_config.py", 298, ""), ("README.md", 9965, ""), ("birefnet.py", 91896, ""), ("config.json", 405, ""),
        ("handler.py", 4762, ""),
        ("model.safetensors", 444473596, "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154")), "MIT"),
    TripoSGItem("triposg", "TripoSG", TRIPOSG, (
        ("model_index.json", 525, ""), ("README.md", 1465, ""),
        ("feature_extractor_dinov2/preprocessor_config.json", 436, ""), ("image_encoder_dinov2/config.json", 1104, ""),
        ("transformer/config.json", 191, ""), ("vae/config.json", 335, ""),
        ("image_encoder_dinov2/model.safetensors", 1217522888,
         "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23"),
        ("transformer/diffusion_pytorch_model.safetensors", 5758280104,
         "9192b5923f7b605b394192809aa2ceb73bf0f4009674d8e3b999b45bb97d4bf2"),
        ("vae/diffusion_pytorch_model.safetensors", 970685468,
         "a2e667c24927a5a35e5f19fcb4c75890e9399aa966b6db8131d7df733a750c8b")), "MIT"),
    Pixal3DItem("pixal3d", "Pixal3D (with MoGe-2 and NAF)", pixal3d_weights.REPO, (),
                "MIT (Pixal3D, MoGe-2), Apache-2.0 (NAF)"),
)
ITEMS = {i.key: i for i in tuple(CKPTS.values()) + _OTHERS}
COMMON = ("trellis2_config", "trellis_ss_dec", "dinov3", "birefnet")


# ----------------------------------------------------------------------------- which model needs what

def pipeline_keys(pipeline):
    """Items of a TRELLIS.2 pipeline type (the engine loads all of them)."""
    return COMMON + tuple(i.key for name, i in CKPTS.items() if name not in EXCLUDED[pipeline])


@dataclass(frozen=True)
class AnyPipeline:
    """In a model's needs: one complete pipeline, whichever; resolve() chooses the same one for the whole run."""
    preferred: str = ""                   # between equal choices (the model's default option), "" = no preference


def mesh_texture_keys(extra=None):
    """The texture stage on any mesh: the shape encoder and a pipeline with the texture model of its resolution
    (without options: any pipeline, as the model works with either resolution)."""
    resolution = (extra or {}).get("resolution")
    if resolution is None:
        return ("trellis2_shape_enc", AnyPipeline("1024"))
    if int(resolution) == 512:
        return ("trellis2_shape_enc",) + pipeline_keys("512")
    return ("trellis2_shape_enc",) + pipeline_keys("1024")       # a subset of 1024_cascade's


def resolve(needs):
    """Item keys of a run, once each. If something needs AnyPipeline, ONE pipeline serves every such need: the one that
    leaves least to download together with the fixed needs (nothing, when one is complete or a spec names its own), then
    the smallest, then the preferred one, then 512."""
    needs = list(dict.fromkeys(needs))
    keys = [n for n in needs if not isinstance(n, AnyPipeline)]
    anyone = [n for n in needs if isinstance(n, AnyPipeline)]
    if anyone:
        def cost(p):
            items = [ITEMS[k] for k in dict.fromkeys(keys + list(pipeline_keys(p)))]
            return (sum(i.download_bytes for i in items if not i.present()), sum(i.total_bytes for i in items),
                    not any(n.preferred == p for n in anyone), p != "512")
        keys += pipeline_keys(min(PIPELINES, key=cost))
    return list(dict.fromkeys(keys))


PIXAL3D_KEYS = ("pixal3d", "trellis2_config", "trellis2_shape_dec", "trellis2_tex_dec", "trellis_ss_dec", "dinov3",
                "birefnet")


def missing(needs):
    return [ITEMS[k] for k in resolve(needs) if not ITEMS[k].present()]


# ----------------------------------------------------------------------------- the plan of a run

@dataclass
class Plan:
    missing: list                         # Items, shared ones once
    disks: list = field(default_factory=list)       # (path, required bytes at the peak, free bytes), one per disk

    @property
    def ready(self):
        return not self.missing

    @property
    def download_bytes(self):
        return sum(i.download_bytes for i in self.missing)

    @property
    def disk_bytes(self):
        return sum(i.disk_bytes for i in self.missing)

    @property
    def peak_bytes(self):
        """More space needed at the peak, all disks together."""
        return sum(required for _, required, _ in self.disks)

    @property
    def free_bytes(self):
        """On the disk with the least room left for its share."""
        return min((d for d in self.disks), key=lambda d: d[2] - d[1])[2] if self.disks else 0

    @property
    def enough(self):
        return all(free >= required + MARGIN for _, required, free in self.disks)

    @property
    def gated(self):
        return [i for i in self.missing if i.gated]


def plan_items(items):
    items = [i for i in items if not i.present()]
    groups = {}
    for i in items:
        groups.setdefault(_disk(i.location)[0], []).append(i)
    disks = []
    for members in groups.values():
        held = peak = 0
        for i in members:                 # in the order fetch() follows
            at_peak, at_end = i.required_bytes()
            peak, held = max(peak, held + at_peak), held + at_end
        disks.append((str(members[0].location), peak, _disk(members[0].location)[1]))
    return Plan(items, disks)


def plan(specs, extra=None):
    """What a run with these ModelSpecs (background + shape + texture) still has to download.
    extra: {spec.key: the options chosen for it}."""
    keys = [k for s in specs for k in s.needs((extra or {}).get(s.key))]
    return plan_items(missing(keys))


# ----------------------------------------------------------------------------- the download

def fetch(items, cancel=None):
    """Generator of Progress until every item is present; raises DownloadError. Setting the threading.Event `cancel`
    (or closing the generator) stops it; a new call with the same items resumes."""
    p = plan_items(items)
    items = p.missing
    if not items:
        return
    if not p.enough:
        raise DownloadError("disk", "Not enough disk space: " + "; ".join(
            f"{path} needs {required / 1e9:.1f} GB and has {free / 1e9:.1f} GB free" for path, required, free in p.disks
            if free < required + MARGIN))
    before = {i.key: i.fetched_bytes() for i in items}
    total = sum(max(0, i.total_bytes - before[i.key]) for i in items)
    env = dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0", HF_HUB_DISABLE_PROGRESS_BARS="1",
               HF_HUB_DISABLE_XET="1",    # plain HTTP: partial files are resumed and their size is the progress
               HF_HUB_VERBOSITY="error",  # its warnings print download URLs, which can be signed
               HF_HUB_ENABLE_HF_TRANSFER="0", PYTHONUNBUFFERED="1")
    child = subprocess.Popen([sys.executable, str(ROOT / "model_weights.py")] + [i.key for i in items], cwd=ROOT, env=env,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    lines = queue.Queue()

    def read():
        for line in child.stdout:
            lines.put(line)
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    state, error, done, ended = ("download", items[0].name, ""), None, 0, False
    try:
        while not ended:
            if cancel is not None and cancel.is_set():
                raise DownloadError("cancelled", "Download stopped; it resumes from here next time")
            try:
                line = lines.get(timeout=0.5)
                if line is None:
                    ended = True
                else:
                    message = json.loads(line)
                    if "error" in message:
                        error = DownloadError(message["error"], message["message"])
                    else:
                        state = (message["phase"], message["item"], message["text"])
            except queue.Empty:
                pass
            done = max(done, min(total, sum(i.fetched_bytes() - before[i.key] for i in items)))
            yield Progress(state[0], state[1], done, total, state[2])
        code = child.wait()
        if error is not None:
            raise error
        absent = [i.name for i in items if not i.present()]
        if code or absent:
            raise DownloadError("other", f"The download ended early (exit code {code}); missing: {', '.join(absent)}")
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()
        child.stdin.close()


def _classify(error, item):
    """(kind, message) of an exception in the child. Messages are ours: the library's may hold signed URLs."""
    import errno
    import ssl
    import urllib.error
    from http.client import HTTPException

    from huggingface_hub import errors
    if isinstance(error, DownloadError):
        return error.kind, str(error)
    chain, e = [], error
    while e is not None and e not in chain:
        chain.append(e)
        e = e.__cause__ or e.__context__
    status = {getattr(getattr(e, "response", None), "status_code", None) for e in chain}
    if any(isinstance(e, errors.GatedRepoError) for e in chain) or (item.gated and status & {401, 403}):
        return "gated", item.gate_help
    if any(getattr(e, "errno", None) == errno.ENOSPC or getattr(e, "winerror", None) == 112 for e in chain):
        return "disk", f"The disk is full while fetching {item.name}; free some space and start again: it resumes"
    # requests in huggingface_hub 0.x, httpx from 1.0: any of their errors without an HTTP answer is the connection (also
    # one that drops in the middle of a file: ChunkedEncodingError, RemoteProtocolError), or the server failing (5xx, 429)
    http = [e for e in chain if type(e).__module__.split(".")[0] in ("requests", "urllib3", "httpx", "httpcore")]
    broken = bool(http) and not (status - {None})
    if broken or any(c and (c >= 500 or c == 429) for c in status) or any(isinstance(e, (
            ConnectionError, TimeoutError, ssl.SSLError, HTTPException, urllib.error.URLError,
            errors.LocalEntryNotFoundError, errors.OfflineModeIsEnabled)) for e in chain):
        return "network", (f"The connection to the server of {item.name} failed or dropped; check the network and start "
                           "again: it resumes")
    return "other", f"{item.name}: {type(error).__name__} (details in the console)"


def _child(keys):
    out, sys.stdout = sys.stdout, sys.stderr       # stdout carries only the messages to fetch()

    def send(**message):
        print(json.dumps(message), file=out, flush=True)

    def parent_gone():                    # the app died: do not keep downloading
        sys.stdin.read()
        os._exit(1)
    threading.Thread(target=parent_gone, daemon=True).start()
    from filelock import FileLock, Timeout
    lock = hub_cache() / ".trellis2-download.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    item = ITEMS[keys[0]]
    try:
        with FileLock(str(lock), timeout=0):
            for item in (ITEMS[k] for k in keys):
                item.fetch(lambda phase, i, text: send(phase=phase, item=i.name, text=text))
        return 0
    except Timeout:
        send(error="busy", message="Another download is running on this machine; wait for it to end")
    except Exception as e:
        kind, message = _classify(e, item)
        if kind == "other" and not isinstance(e, DownloadError):
            import traceback
            traceback.print_tb(e.__traceback__)    # without the message: it may hold a signed URL
        send(error=kind, message=message)
    return 1


if __name__ == "__main__":
    # run as the module `model_weights`: its classes must be the ones the imported modules see
    import model_weights
    code = model_weights._child(sys.argv[1:])
    sys.stdout.flush()
    os._exit(code)                        # the thread reading stdin would block a normal exit
