"""Web UI for TRELLIS.2 on consumer GPUs: generate GLBs from images and browse every GLB produced.

Tabs: Generate (the normal mode: image -> GLB in one go), Staged (background removal -> shape -> texture, a model per
stage and every result saved, staged_ui.py) and Gallery.

Built on engine.py (weight streaming, BiRefNet, per-pipeline model selection). The 3D viewer renders
in the browser of whoever is looking, so the server does no preview rendering; gallery thumbnails
are rendered on the CPU.

Usage:
    source env.sh
    python app.py                          # http://127.0.0.1:7860
    python app.py --host 0.0.0.0           # reachable from the local network (no auth by default!)
    python app.py --host 0.0.0.0 --auth user:password
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage statistics sent to Gradio

import argparse
import hashlib
import json
import random
import time
from datetime import datetime
from pathlib import Path

import gradio as gr

import downloads_ui
import staged_ui
from engine import MESHOPT_MAX_FACES, ROOT, Engine, Timer, available_pipelines
from model_weights import missing, pipeline_keys

TITLE = "TRELLIS.2 on consumer GPUs"
MAX_SEED = 2**31 - 1
# the tables of seconds and memory: one line per cell, scrolling sideways when the column is narrow
CSS = """
.stats { padding: 8px 12px; }
.stats table { display: block; width: max-content; max-width: 100%; overflow-x: auto; }
.stats th, .stats td { white-space: nowrap; word-break: normal; overflow-wrap: normal; }
"""
THUMBS = ROOT / "cache" / "thumbnails"
PIPELINE_HELP = {                              # every TRELLIS.2 pipeline type, in the order of the menu
    "512": "512 — fastest (a few minutes)",
    "1024": "1024 direct — more detail, no 512 models",
    "1024_cascade": "1024 cascade — 512 shape refined to 1024",
}


# ----------------------------------------------------------------------------- generation

def make_generate(out_root, registry, runtime):
    def generate(image, pipeline, seed, randomize, steps, texture_size, decimation, normal_map, remove_hidden,
                 export_device, simplifier, alpha_mask=False, progress=gr.Progress(track_tqdm=True)):
        if image is None:
            raise gr.Error("Upload an image first.")
        if randomize:
            seed = random.randint(0, MAX_SEED)
        if pipeline.startswith("model:"):
            # another registered shape model: background removal, that model, then TRELLIS.2's texture on its mesh
            yield from generate_staged(image, pipeline[len("model:"):], seed, steps, texture_size, decimation,
                                       normal_map, remove_hidden, simplifier, alpha_mask, progress)
            return
        job = out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
        job.mkdir(parents=True, exist_ok=True)
        image.save(job / "input.png")

        progress(0, desc="Removing background")
        engine = runtime.engine([pipeline])        # the one built at startup; rebuilt if this pipeline came later
        timer = Timer(verbose=False)
        with timer("preprocess"):
            processed = engine.preprocess(image)
        processed.save(job / "processed.png")
        yield processed, None, None, f"Background removed in {timer.rows[-1]['seconds']} s. Generating…", seed

        report = engine.generate(processed, job / "model.glb", pipeline=pipeline, seed=int(seed),
                                 steps=int(steps), texture_size=int(texture_size),
                                 decimation=int(decimation), normal_map=bool(normal_map),
                                 remove_hidden=bool(remove_hidden), preprocessed=True,
                                 bvh=None if export_device == "gpu" else "cpu",
                                 texture_fill="gpu" if export_device == "gpu" else "telea",
                                 simplifier=simplifier, alpha_mask=bool(alpha_mask))
        report["stages"] = timer.rows + report["stages"]
        report["total_seconds"] = round(sum(r["seconds"] for r in report["stages"]), 1)
        (job / "report.json").write_text(json.dumps(report, indent=1))
        try:
            from preview_glb import thumbnail
            thumbnail(job / "model.glb", job / "thumbnail.png")
        except Exception as e:  # a missing thumbnail must not lose the GLB
            print("thumbnail failed:", e)
        yield processed, str(job / "model.glb"), str(job / "model.glb"), summary(report), seed

    def generate_staged(image, key, seed, steps, texture_size, decimation, normal_map, remove_hidden, simplifier,
                        alpha_mask, progress):
        from stages.artifacts import Job, read_meta
        from stages.registry import ShapeParams, TextureParams
        job = Job.create(out_root, image, registry, runtime)
        bg = job.run_background(background_for(registry, key))
        processed = str(bg / "rgba.png")
        yield processed, None, None, "Background removed. Generating the shape…", seed
        shape = job.run_shape(key, ShapeParams(seed=int(seed)), background=bg,
                              progress=lambda f, t: progress(f * 0.5, desc=t))
        tex = job.run_texture(texturer_for(registry, key),
                              TextureParams(seed=int(seed), steps=int(steps), texture_size=int(texture_size),
                                            faces=int(decimation), simplifier=simplifier,
                                            normal_map=bool(normal_map), remove_hidden=bool(remove_hidden),
                                            alpha_mask=bool(alpha_mask)),
                              shape=shape, background=bg, progress=lambda f, t: progress(0.5 + f * 0.5, desc=t))
        glb = str(tex / "model.glb")
        metas = [read_meta(bg), read_meta(shape), read_meta(tex)]
        text = "\n\n".join(f"**{m.get('label')}**: {m.get('seconds')} s, device peak {m.get('device_peak_gib', '?')} GiB"
                            for m in metas)
        yield processed, glb, glb, text, seed
    return generate


def native_texturer(registry, shape_key):
    """The texturer that continues from `shape_key`'s own state (Pixal3D's native texture), or None."""
    fmt = registry.get("shape", shape_key).state_format
    return next((t.key for t in registry.list("texture", only_available=False) if fmt and fmt in t.accepts_states),
                None)


def texturer_for(registry, shape_key):
    """Normal mode: the shape model's native texturer when there is one, else TRELLIS.2's texture on its mesh."""
    return native_texturer(registry, shape_key) or "trellis2_mesh"


def background_for(registry, shape_key):
    """Normal mode: the shape model's preferred background model when it is registered, else the default one."""
    pref = registry.get("shape", shape_key).preferred_background
    return pref if pref in registry.specs["background"] else registry.default("background").key


def run_needs(registry, pipeline):
    """The models a Generate run uses, as [(stage, key), ...]. A TRELLIS.2 pipeline's weights are those of its shape
    entry: the engine loads all of them, background and texture included."""
    if not pipeline.startswith("model:"):
        return [("shape", f"trellis2_{pipeline}")]
    key = pipeline[len("model:"):]
    return [("background", background_for(registry, key)), ("shape", key), ("texture", texturer_for(registry, key))]


def recommended(registry, pipeline):
    """The values set when a pipeline is chosen: those of the texturer that the run uses (ModelSpec.recommended)."""
    if not pipeline.startswith("model:"):
        return staged_ui.recommended_texture(registry, "trellis2", f"trellis2_{pipeline}")
    key = pipeline[len("model:"):]
    return staged_ui.recommended_texture(registry, texturer_for(registry, key), key)


def steps_info(others):
    """What the steps reach: with another shape model only the texture (its shape runs at its own steps)."""
    own = ", ".join(f"{s.label.split(' — ')[0]} {s.recommended['steps']}" for s in others if "steps" in s.recommended)
    return "TRELLIS.2 pipelines: every stage." + (f" Other models: only the texture; the shape keeps its own ({own})."
                                                  if own else "")


def other_label(registry, spec):
    """Normal mode's entry for another shape model: "Pixal3D (native texture)" or "<label> + TRELLIS.2 texture"."""
    if native_texturer(registry, spec.key):
        return f"{spec.label.split(' — ')[0]} (native texture)"
    return f"{spec.label} + TRELLIS.2 texture"


def summary(report):
    p = report.get("params") or report.get("args") or {}  # "args": reports written by generate.py
    lines = [f"**{report.get('total_seconds', '?')} s total** · pipeline `{p.get('pipeline', '?')}` · "
             f"seed {p.get('seed', '?')} · texture {p.get('texture_size', '?')} · "
             f"{p.get('decimation', '?')} faces target"
             + (" · normal map" if p.get('normal_map') else "")
             + (" · hidden faces dropped" if p.get('remove_hidden') else "")
             + (" · meshoptimizer simplification" if p.get('simplifier') == "meshopt" else "")
             + (" · transparent backdrops removed (alpha mask)" if p.get('alpha_mask') else "")
             + (f" · export BVH {p['bvh']}, texture fill {p['texture_fill']}" if p.get('bvh') else ""),
             "", "| Stage | Seconds | GPU peak (GiB) | Process RAM (GiB) |", "|---|---|---|---|"]
    for r in report.get("stages", []):
        lines.append(f"| {r['stage']} | {r['seconds']} | {r['peak_alloc_gib']} | {r['rss_now_gib']} |")
    if report.get("glb_bytes"):
        lines.append(f"\nGLB size: {report['glb_bytes'] / 2**20:.1f} MiB")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- gallery

def find_report(glb):
    for cand in (glb.with_suffix(".json"), glb.parent / "report.json"):
        if cand.exists():
            try:
                return json.loads(cand.read_text())
            except Exception:
                pass
    return None


def thumb_for(glb):
    own = glb.parent / "thumbnail.png"
    if glb.name == "model.glb" and own.exists():
        return own
    key = hashlib.sha1(f"{glb.resolve()}:{glb.stat().st_mtime_ns}".encode()).hexdigest()[:20]
    cached = THUMBS / f"{key}.png"
    if not cached.exists():
        from preview_glb import thumbnail
        THUMBS.mkdir(parents=True, exist_ok=True)
        thumbnail(glb, cached)
    return cached


def make_gallery(dirs):
    def scan(progress=gr.Progress()):
        # staged jobs: the untextured shapes (shape/*) are intermediates, not models to browse
        glbs = sorted({p.resolve() for d in dirs for p in Path(d).rglob("*.glb") if p.parent.parent.name != "shape"},
                      key=lambda p: p.stat().st_mtime, reverse=True)
        items, paths = [], []
        for glb in progress.tqdm(glbs, desc="Thumbnails"):
            try:
                thumb = thumb_for(glb)
            except Exception as e:
                print(f"thumbnail failed for {glb}: {e}")
                continue
            label = glb.parent.name if glb.name == "model.glb" else glb.stem
            items.append((str(thumb), f"{label} · {glb.stat().st_size / 2**20:.0f} MiB"))
            paths.append(str(glb))
        return items, paths, f"{len(paths)} models found."

    def select(paths, evt: gr.SelectData):
        glb = Path(paths[evt.index])
        when = datetime.fromtimestamp(glb.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        report = find_report(glb)
        info = f"`{glb}`\n\n{when} · {glb.stat().st_size / 2**20:.1f} MiB"
        if report:
            info += "\n\n" + summary(report)
        return str(glb), str(glb), info
    return scan, select


# ----------------------------------------------------------------------------- UI

def build_ui(engine, out_root, gallery_dirs, staged_root=None, offered=tuple(PIPELINE_HELP), models=None,
             stream=True):
    """`engine`: None when no TRELLIS.2 pipeline is downloaded yet; the runtime then builds it at the first run.
    `offered`: TRELLIS.2 pipeline types in the menus. `models`: downloads_ui.Models (tests pass their own)."""
    from stages.registry import REGISTRY, Runtime, discover
    registry = discover(REGISTRY)
    models = models or downloads_ui.Models(registry)
    runtime = Runtime(stream=engine.stream if engine else stream)
    runtime.set_engine(engine)
    del engine                                     # only the runtime keeps it, so that it can be replaced
    # normal mode: TRELLIS.2's pipelines, then any other registered shape model (stages/)
    others = [s for s in registry.list("shape", only_available=False) if not s.key.startswith("trellis2_")]
    entries = [(PIPELINE_HELP.get(p, p), p) for p in offered] \
        + [(other_label(registry, s), f"model:{s.key}") for s in others]
    pipeline_menu = downloads_ui.Menu(models, [(label, value, run_needs(registry, value)) for label, value in entries])
    generate = make_generate(out_root, registry, runtime)
    scan, select = make_gallery(gallery_dirs)

    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"## {TITLE} — image to 3D")
        window = downloads_ui.DownloadWindow(models)
        with gr.Tab("Generate") as generate_tab:
            with gr.Row():
                with gr.Column(scale=1):
                    image = gr.Image(label="Input image", type="pil", image_mode="RGBA", height=360)
                    choices, notes, first = pipeline_menu.read()
                    pipeline = gr.Radio(choices, value=first, label="Pipeline")
                    if notes:
                        gr.Markdown(notes, elem_classes="dl-note")
                    gr.Markdown(staged_ui.RECOMMENDED_NOTE, elem_classes="dl-note")
                    reset = gr.Button("Set the recommended values again", size="sm")
                    start = {k: v for k, v in recommended(registry, first).items() if not isinstance(v, dict)}
                    with gr.Row():
                        seed = gr.Number(value=42, precision=0, label="Seed", minimum=0, maximum=MAX_SEED)
                        randomize = gr.Checkbox(value=False, label="Random seed")
                    texture = gr.Radio([1024, 2048, 4096], value=start.get("texture_size", 2048), label="Texture size")
                    decimation = gr.Slider(5_000, 1_000_000, value=start.get("faces", 500_000), step=5_000,
                                           label="Target faces",
                                           info="Low poly (5k-50k) keeps fine detail in the normal map")
                    normal_map = gr.Checkbox(value=True, label="Bake normal map",
                                             info="Detail of the full-resolution surface in a texture")
                    remove_hidden = gr.Checkbox(value=True, label="Drop hidden inner surface",
                                                info="Faces never seen from outside; the budget goes to the visible surface")
                    with gr.Accordion("Advanced", open=False):
                        steps = gr.Slider(4, 50, value=start.get("steps", 12), step=1, label="Sampling steps",
                                          info=steps_info(others))
                        export_device = gr.Radio([("GPU (faster)", "gpu"), ("CPU (previous behavior)", "cpu")],
                                                 value="gpu", label="Export: closest-point queries and texture fill",
                                                 info="Same surface; CPU = libigl + cv2 inpainting")
                        simplifier = gr.Radio([("Auto", "auto"), ("CuMesh", "cumesh"), ("meshoptimizer", "meshopt")],
                                              value="auto", label="Final simplification",
                                              info=f"Auto: meshoptimizer (CPU) at or below {MESHOPT_MAX_FACES // 1000}k faces, "
                                                   "fewer gaps in thin parts; CuMesh above")
                        alpha_mask = gr.Checkbox(value=start["alpha_mask"], label="Remove transparent backdrops",
                                                 info="Transparent texels become cut-outs (glTF alpha mask, cutoff 0.1) "
                                                      "instead of black planes in viewers; may also remove very "
                                                      "transparent glass")
                    run = gr.Button("Generate", variant="primary")
                with gr.Column(scale=2):
                    processed = gr.Image(label="Background removed", type="pil", height=240, interactive=False)
                    model = gr.Model3D(label="Result", height=520, display_mode="solid",
                                       clear_color=(0.92, 0.92, 0.92, 1.0))
                    download = gr.File(label="Download GLB", interactive=False)
                    stats = gr.Markdown(elem_classes="stats")

            def needs(image, pipeline):
                if image is None:
                    raise gr.Error("Upload an image first.")
                return run_needs(registry, pipeline), None

            def start(event, **names):
                event.success(generate, [image, pipeline, seed, randomize, steps, texture, decimation, normal_map,
                                         remove_hidden, export_device, simplifier, alpha_mask],
                              [processed, model, download, stats, seed],
                              concurrency_id="gpu", concurrency_limit=1, **names) \
                    .then(lambda: gr.update(interactive=True), None, [run], api_name=False, show_progress="hidden")

            menus = [(pipeline, pipeline_menu)]
            window.guard(run, needs, [image, pipeline], start, menus)

            def recommend(pipeline):
                return [recommended(registry, pipeline)[name] for name in staged_ui.TEXTURE_FIELDS + ("alpha_mask",)]

            values = [steps, texture, decimation, simplifier, normal_map, remove_hidden, alpha_mask]
            pipeline.change(recommend, [pipeline], values, api_name=False, show_progress="hidden")
            reset.click(recommend, [pipeline], values, api_name=False, show_progress="hidden")

        with gr.Tab("Staged") as staged_tab:
            from stages.reproject.core import landmarks_model, landmarks_python
            staged_opened = staged_ui.build_staged_tab(
                registry, runtime, staged_root or out_root.parent / "staged", window,
                landmarks_ready=landmarks_python() is not None and landmarks_model() is not None)
        staged_opened(staged_tab.select)
        # the menus were made when the server started: a download since then changes their labels
        # not on the load event itself: that update made the page loop when the Staged tab was opened (Svelte's
        # effect_update_depth_exceeded, Gradio 6.15); after an empty event it does not
        downloads_ui.refresh(demo.load(lambda: None, api_name=False).then, menus)
        downloads_ui.refresh(generate_tab.select, menus)

        with gr.Tab("Gallery") as gallery_tab:
            paths = gr.State([])
            with gr.Row():
                refresh = gr.Button("Refresh", scale=0)
                count = gr.Markdown()
            with gr.Row():
                with gr.Column(scale=1):
                    gallery = gr.Gallery(label="All generated models (newest first)", columns=4,
                                         height=640, allow_preview=False)
                with gr.Column(scale=1):
                    g_model = gr.Model3D(label="Selected model", height=520, display_mode="solid",
                                         clear_color=(0.92, 0.92, 0.92, 1.0))
                    g_file = gr.File(label="Download GLB", interactive=False)
                    g_info = gr.Markdown(elem_classes="stats")
            refresh.click(scan, None, [gallery, paths, count])
            gallery_tab.select(scan, None, [gallery, paths, count])
            gallery.select(select, [paths], [g_model, g_file, g_info])
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the local network")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--auth", default=None, help="user:password required to open the UI")
    ap.add_argument("--pipelines", nargs="+", default=None,
                    choices=list(PIPELINE_HELP), help="pipeline types to offer (default: all of them)")
    ap.add_argument("--outputs", default=str(ROOT / "outputs" / "app"), help="where new jobs are saved")
    ap.add_argument("--staged-outputs", default=str(ROOT / "outputs" / "staged"),
                    help="where the jobs of the Staged tab are saved")
    ap.add_argument("--gallery", nargs="+", default=None,
                    help="folders scanned (recursively) for GLBs (default: ./outputs)")
    ap.add_argument("--no-stream", action="store_true", help="disable weight streaming")
    ap.add_argument("--attn", default=None, choices=["auto", "flash_attn", "sdpa"],
                    help="attention backend (default: ATTN_BACKEND, else auto = flash_attn on CUDA when installed)")
    args = ap.parse_args()
    if args.attn is not None:
        os.environ["ATTN_BACKEND"] = os.environ["SPARSE_ATTN_BACKEND"] = args.attn

    offered = [p for p in PIPELINE_HELP if p in (args.pipelines or PIPELINE_HELP)]
    # the complete ones are loaded now, the others when a run needs them (available_pipelines() alone does not look at
    # DINOv3, BiRefNet and the structure decoder)
    present = [p for p in available_pipelines() if not missing(pipeline_keys(p))]
    pipelines = [p for p in offered if p in present]
    out_root = Path(args.outputs)
    gallery_dirs = [Path(d) for d in (args.gallery or [ROOT / "outputs"])]
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if pipelines:
        engine = Engine(pipelines=pipelines, stream=not args.no_stream, verbose=False)
        print(f"Engine ready in {time.time() - t0:.1f} s · pipelines {pipelines} · models {sorted(engine.pipe.models)}")
    else:
        engine = None
        os.environ.setdefault("HF_HUB_OFFLINE", "1")      # as Engine does: only a download by the user goes online
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        print("No TRELLIS.2 pipeline is complete on this computer: the web UI offers the download at the first run.")

    demo = build_ui(engine, out_root, gallery_dirs, Path(args.staged_outputs), offered, stream=not args.no_stream)
    del engine                                # the runtime keeps it
    demo.queue(default_concurrency_limit=1)  # one GPU: one generation at a time, others wait in line
    auth = tuple(args.auth.split(":", 1)) if args.auth else None
    demo.launch(server_name=args.host, server_port=args.port, auth=auth, ssr_mode=False,
                css=CSS + downloads_ui.CSS + staged_ui.CSS,
                allowed_paths=[str(out_root), str(THUMBS), args.staged_outputs] + [str(d) for d in gallery_dirs])


if __name__ == "__main__":
    main()
