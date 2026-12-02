"""Post-process `reproject`: the input photo projected onto the visible part of the base-color texture, optionally
aligned with face landmarks (see core.py). Opt-in, off by default; the GLB is copied unchanged when the camera fit
is not trusted."""
from stages.registry import ModelSpec, Option, Requirements

OPTION_NAMES = ("landmarks", "min_iou", "min_ncc", "flow")


class Reproject:
    def __init__(self, runtime):
        self.runtime = runtime

    def apply(self, glb, rgba, output, ctx, **options):
        import numpy as np
        from stages.registry import options_with_defaults
        from stages.reproject.core import Options, reproject
        if self.runtime is not None:
            self.runtime.prepare_gpu()
        opts = options_with_defaults(_SPEC[0], options)
        alpha = np.array(rgba.getchannel("A")) if rgba.mode == "RGBA" else None
        photo = getattr(ctx, "input_image", None)
        # the full-resolution input when it is the same picture as the cut-out (same aspect), else the cut-out
        if photo is None or abs(photo.width / photo.height - rgba.width / rgba.height) > 0.01:
            photo = rgba
        photo_np = np.array(photo.convert("RGB"))
        if alpha is None:
            fg = np.ones(photo_np.shape[:2], bool)
        else:
            from PIL import Image
            fg = np.array(Image.fromarray(alpha).resize((photo_np.shape[1], photo_np.shape[0]), Image.BILINEAR)) > 127
        lines = []

        def log(s):
            lines.append(s)
        with ctx.stage("reproject"):
            report = reproject(glb, photo_np, fg, output, Options(**opts), ctx.workdir, log)
        report["log"] = lines
        return report

    def unload(self):
        pass


def _landmarks_ready():
    from stages.reproject.core import landmarks_model, landmarks_python
    return landmarks_python() is not None and landmarks_model() is not None


_SPEC = []


def register(registry):
    spec = ModelSpec(
        stage="post", key="reproject", label="Photo reprojection (front view)",
        factory=Reproject,
        requirements=Requirements(vram_gib=2.1, ram_gib=4.2,
                                  license="our code (MIT); OpenCV Apache-2.0; MediaPipe Face Landmarker Apache-2.0 "
                                          "(optional, own environment)",
                                  measured_on="Radeon 780M: reserved 2.04, process RSS 4.2 (staged job: includes the earlier "
                                              "stages); RTX 3060 (prototype: 1.6-1.7 GiB allocated, RSS 1.8-2.0 GiB)"),
        options=(Option("landmarks", False, "Align faces with landmarks",
                        info="MediaPipe Face Landmarker (Apache-2.0); needs tools/setup_landmarks.sh"),
                 Option("min_iou", 0.88, "Minimum silhouette IoU", minimum=0, maximum=1),
                 Option("min_ncc", 0.12, "Minimum photo/texture correlation", minimum=-1, maximum=1),
                 Option("flow", True, "Optical-flow registration")),
        description="Projects the photo onto the texels seen from the photo's camera and blends it in; "
                    "leaves the GLB unchanged when the camera fit is not trusted.")
    registry.add(spec)
    _SPEC.append(spec)
