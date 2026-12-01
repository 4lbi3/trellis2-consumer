"""TripoSG as a stage-2 shape generator (stages/registry.py contract, docs/MODEL_REGISTRY.md).

Cheap to import: torch, transformers and the networks are imported in the factory only.
Not selectable yet: `available()` stays False until the model is measured within the ship limits
(device peak <= 5.0 GiB, RSS <= 8 GiB) on CUDA and on ROCm.
"""
REPO, REV = "VAST-AI/TripoSG", "2c1c516d22d58db486a058d98d31bb6177344e06"
VERIFIED = False   # set True only after the 6 GB (CUDA) and Radeon 780M (ROCm) measurements


class TripoSGGenerator:
    def __init__(self, runtime=None):
        self.runtime, self.impl = runtime, None

    def _impl(self):
        if self.impl is None:
            import torch
            from huggingface_hub import snapshot_download
            from .pipeline import TripoSG
            path = snapshot_download(REPO, revision=REV, local_files_only=True)
            self.impl = TripoSG(path, device="cuda", dtype=torch.float16, log=lambda *a: None)
        return self.impl

    def generate(self, rgba, params, ctx):
        import numpy as np
        import trimesh
        from .pipeline import prepare_image
        impl = self._impl()
        extra = params.extra or {}
        steps = params.steps or 50
        with ctx.stage("triposg_image"):
            emb = impl.encode_image(prepare_image(rgba))
        with ctx.stage("triposg_sample"):
            lat = impl.sample(emb, seed=params.seed, steps=steps, guidance=float(extra.get("guidance", 7.0)))
        with ctx.stage("triposg_decode"):
            v, f, _ = impl.decode(lat)
        # interchange frame: +Y up, front +Z (TripoSG's own frame), centred on the box, longest side 1
        lo, hi = v.min(0), v.max(0)
        v = (v - (lo + hi) / 2) / float((hi - lo).max())
        mesh = trimesh.Trimesh(v.astype(np.float32), f, process=False)
        return _result(mesh, {"seed": params.seed, "steps": steps, "guidance": float(extra.get("guidance", 7.0)),
                              "faces": int(len(f))})

    def unload(self):
        if self.impl is not None:
            self.impl.unload()
        self.impl = None


def _result(mesh, info):
    from stages.registry import ShapeResult
    return ShapeResult(mesh=mesh, state=None, info=info)


def register(registry):
    from stages.registry import ModelSpec, Option, Requirements, weights_present

    def available():
        if not VERIFIED:
            return False, "TripoSG port not yet verified within 5 GiB on CUDA and ROCm"
        return weights_present(REPO, REV), "weights not downloaded"

    registry.add(ModelSpec(
        stage="shape", key="triposg", label="TripoSG — characters and faces (shape only)",
        factory=TripoSGGenerator,
        requirements=Requirements(vram_gib=5.0, ram_gib=8.0, backends=frozenset({"cuda", "rocm"}),
                                  license="our code MIT (clean-room, see stages/triposg/README.md), weights MIT",
                                  weights=((REPO, REV),), measured_on="not yet measured"),
        options=(Option("guidance", 7.0, "Guidance scale", minimum=1, maximum=15),),
        description="TripoSG geometry (MIT weights, our implementation). Texture with trellis2_mesh.",
        available=available,
    ))
