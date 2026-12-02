"""Staged tab of the web UI: background removal -> shape -> texture (+ photo reprojection), each stage with its own
model and saved result, so a job can stop, be inspected, switch model and resume from any stage.

Models come from the registry (stages/, docs/MODEL_REGISTRY.md), all of them: weights still to download are offered when
a run starts (downloads_ui.py). Jobs are folders under the staged output directory (layout in stages/artifacts.py).
"""
import json
import random
from datetime import datetime
from pathlib import Path

import gradio as gr

from downloads_ui import Menu
from stages.artifacts import Job, read_meta, shape_preview
from stages.registry import ShapeParams, TextureParams

MAX_SEED = 2**31 - 1


def _label_artifact(job_root, folder):
    meta = read_meta(folder)
    rel = Path(folder).relative_to(job_root)
    bits = [meta.get("label") or meta.get("model", "?")]
    p = meta.get("params") or {}
    if "seed" in p:
        bits.append(f"seed {p['seed']}")
    if meta.get("faces"):
        bits.append(f"{meta['faces'] / 1e6:.2f}M faces" if meta["faces"] >= 1e5 else f"{meta['faces']} faces")
    if meta.get("stage") == "texture":
        bits.append(f"{p.get('faces', '?')} faces target, texture {p.get('texture_size', '?')}")
    if meta.get("created"):
        bits.append(meta["created"].replace("T", " ")[5:16])
    return f"{rel} · " + " · ".join(bits)


def _choices(job, stage):
    if job is None:
        return []
    return [(_label_artifact(job.root, f), str(f)) for f in job.artifacts(stage)]


def _summary(meta):
    if not meta:
        return ""
    lines = [f"**{meta.get('label', meta.get('model'))}** · {meta.get('seconds', '?')} s"
             + (f" · GPU reserved peak {meta['reserved_peak_gib']} GiB" if meta.get("reserved_peak_gib") else "")
             + (f" · device peak {meta['device_peak_gib']} GiB" if meta.get("device_peak_gib") else "")
             + (f" · RSS peak {meta['max_rss_gib']} GiB" if meta.get("max_rss_gib") else "")]
    lines += [f"⚠ {w}" for w in meta.get("warnings") or []]
    info = meta.get("info") or {}
    shown = {k: v for k, v in info.items() if k not in ("log", "camera") and not isinstance(v, (dict, list))}
    if shown:
        lines.append("")                       # a new paragraph: one newline would join the two lines
        lines.append(" · ".join(f"{k} {v}" for k, v in shown.items()))
    if meta.get("stages"):
        lines += ["", "| Step | Seconds | GPU peak (GiB) | Device peak (GiB) | RSS (GiB) |", "|---|---|---|---|---|"]
        for r in meta["stages"]:
            lines.append(f"| {r['stage']} | {r['seconds']} | {r['peak_alloc_gib']} | {r.get('device_peak_gib', '')} "
                         f"| {r['rss_now_gib']} |")
    return "\n".join(lines)


def _option_widget(opt, visible):
    label = opt.label or opt.name
    if isinstance(opt.default, bool):
        return gr.Checkbox(value=opt.default, label=label, info=opt.info or None, visible=visible)
    if opt.choices:
        return gr.Radio(list(opt.choices), value=opt.default, label=label, info=opt.info or None, visible=visible)
    if isinstance(opt.default, (int, float)) and opt.minimum is not None and opt.maximum is not None:
        step = 1 if isinstance(opt.default, int) else (opt.maximum - opt.minimum) / 100
        return gr.Slider(opt.minimum, opt.maximum, value=opt.default, step=step, label=label,
                         info=opt.info or None, visible=visible)
    if isinstance(opt.default, (int, float)):
        return gr.Number(value=opt.default, label=label, info=opt.info or None, visible=visible)
    return gr.Textbox(value=str(opt.default), label=label, info=opt.info or None, visible=visible)


class OptionPanel:
    """One widget per option of every model of a stage; only the selected model's are visible."""

    def __init__(self, specs, selected):
        self.slots = []          # (model key, option name, widget)
        for spec in specs:
            for opt in spec.options:
                self.slots.append((spec.key, opt.name, _option_widget(opt, spec.key == selected)))

    @property
    def widgets(self):
        return [w for _, _, w in self.slots]

    def values(self, key, values):
        return {name: v for (k, name, _), v in zip(self.slots, values) if k == key}

    def show(self, key):
        return [gr.update(visible=k == key) for k, _, _ in self.slots]


def build_staged_tab(registry, runtime, jobs_root, window, landmarks_ready):
    jobs_root = Path(jobs_root)
    jobs_root.mkdir(parents=True, exist_ok=True)
    bg_specs = registry.list("background", only_available=False)
    shape_specs = registry.list("shape", only_available=False)
    tex_specs = registry.list("texture", only_available=False)
    menus = {stage: Menu(window.models, [(s.label, s.key, [(stage, s.key)]) for s in specs])
             for stage, specs in (("background", bg_specs), ("shape", shape_specs), ("texture", tex_specs))}
    post_specs = {s.key: s for s in registry.list("post")}
    bg_default, shape_default, tex_default = (menus[s].read()[2] for s in ("background", "shape", "texture"))

    shown = []                                # (dropdown, its Menu)

    def model_menu(stage, default, **kwargs):
        """The stage's model dropdown, with a note on the models that cannot run here."""
        choices, notes, _ = menus[stage].read()
        menu = gr.Dropdown(choices, value=default, label="Model", **kwargs)
        shown.append((menu, menus[stage]))
        if notes:
            gr.Markdown(notes, elem_classes="dl-note")
        return menu

    def job_of(path):
        return Job(path, registry, runtime) if path else None

    def list_jobs():
        jobs = sorted((p for p in jobs_root.iterdir() if (p / "input.png").exists()), key=lambda p: p.name, reverse=True)
        return [(p.name, str(p)) for p in jobs]

    def job_view(path, keep_image=False):
        """Every component that depends on the open job (`tab` below): its results, or all empty with path None. The
        viewers follow the pickers, and the run buttons work again (a run in progress elsewhere goes on)."""
        job = job_of(path)
        bg, sh, tx = _choices(job, "background"), _choices(job, "shape"), _choices(job, "texture")
        image = gr.skip() if keep_image else (str(job.root / "input.png") if job else None)
        return (path, gr.update(choices=list_jobs(), value=path), gr.update(visible=job is not None), image,
                gr.update(choices=bg, value=bg[0][1] if bg else None),
                gr.update(choices=sh, value=sh[0][1] if sh else None),
                gr.update(choices=tx, value=tx[0][1] if tx else None), None,
                gr.update(interactive=True), gr.update(interactive=True), gr.update(interactive=True))

    def refresh_jobs(path):
        return gr.update(choices=list_jobs(), value=path)

    # ------------------------------------------------------------------ actions
    # A run is a chain: start_* (checks, creates the job if there is none, disables the button) -> run_* (the work, in
    # the GPU queue; its result goes to a State) -> finish_* (shows it). finish_* reads the job open at that moment: a
    # run that ends after the user moved to another job stays saved in its own job and does not touch the page. What
    # a run works on (job, result of the stage before) goes through a hidden textbox: its value is fixed when the run is
    # sent, while a State is read, and a dropdown checked against the choices of the open job, when a queued run begins.

    def request(path, source=None):
        return json.dumps([path, source])

    def of_request(text):
        path, source = json.loads(text)
        job = Path(path).resolve()
        if job.parent != jobs_root.resolve() or (source and job not in Path(source).resolve().parents):
            raise gr.Error("Not a job of this folder.")       # the text comes from the browser
        return path, source

    def new_job():
        return job_view(None)

    def open_job(path):
        return job_view(path)

    def detach_job(path):
        """The user changed or removed the input image: the open job belongs to the old one, so it is closed (it
        stays in the list) and the stages are emptied."""
        if not path:
            return [gr.skip()] * 11
        gr.Info("The image changed, so the open job was closed. It stays in the list.")
        return job_view(None, keep_image=True)

    def ensure_job(path, image):
        if path:
            return path
        if image is None:
            raise gr.Error("Upload an image first.")
        return str(Job.create(jobs_root, image, registry, runtime).root)

    # what each run button needs, checked before start_* (downloads_ui.py); the errors are those of start_*
    def need_background(path, image, key):
        if not path and image is None:
            raise gr.Error("Upload an image first.")
        return [("background", key)], None

    def need_shape(path, background, key):
        start_shape(path, background)
        return [("shape", key)], None

    def need_texture(path, shape, key, *opt_values):
        start_texture(path, shape)
        spec, fmt = registry.get("texture", key), read_meta(shape).get("state_format")
        if not spec.accepts_external_mesh and fmt not in spec.accepts_states:
            raise gr.Error(f"{spec.label} needs a shape made by its own model; choose another model for this one.")
        return [("texture", key)], {key: tex_opts.values(key, opt_values)}

    def start_background(path, image):
        path = ensure_job(path, image)
        return request(path), path, refresh_jobs(path), gr.update(visible=True), gr.update(interactive=False)

    def start_upload(path, image, file):
        if file is None:
            raise gr.Error("Choose a mesh file (.glb, .obj, .ply).")
        path = ensure_job(path, image)
        return request(path), path, refresh_jobs(path), gr.update(visible=True)

    def start_shape(path, background):
        if not path or not background:
            raise gr.Error("Run stage 1 first (or pick its result).")
        return request(path, background), gr.update(interactive=False)

    def start_texture(path, shape):
        if not path or not shape:
            raise gr.Error("Run stage 2 first, upload a mesh, or pick a shape result.")
        return request(path, shape), gr.update(interactive=False)

    def enable():
        return gr.update(interactive=True)

    def arrived(path, result):
        """Whether `result` (job, folder) of a finished run belongs to the open job."""
        if not result:
            return False
        if result["job"] != path:
            gr.Info(f"A run of job {Path(result['job']).name} has finished: its result is saved there.")
            return False
        return True

    def run_background(req, key, progress=gr.Progress(track_tqdm=True)):
        path, _ = of_request(req)
        folder = job_of(path).run_background(key, progress=lambda f, t: progress(f, desc=t))
        return {"job": path, "folder": str(folder)}

    def finish_background(path, result):
        if not arrived(path, result):
            return [gr.skip()] * 3
        folder = result["folder"]
        return (gr.update(choices=_choices(job_of(path), "background"), value=folder),) + show_background(folder)

    def show_background(folder):
        if not folder:
            return None, ""
        return str(Path(folder) / "rgba.png"), _summary(read_meta(folder))

    def run_shape(req, key, seed, randomize, steps, *opt_values, progress=gr.Progress(track_tqdm=True)):
        path, background = of_request(req)
        if randomize:
            seed = random.randint(0, MAX_SEED)
        params = ShapeParams(seed=int(seed), steps=int(steps) or None, extra=shape_opts.values(key, opt_values))
        folder = job_of(path).run_shape(key, params, background=background, progress=lambda f, t: progress(f, desc=t))
        return {"job": path, "folder": str(folder), "seed": int(seed)}

    def upload_mesh(req, file):
        path, _ = of_request(req)
        return {"job": path, "folder": str(job_of(path).add_mesh(file if isinstance(file, str) else file.name))}

    def finish_shape(path, result):
        if not arrived(path, result):
            return [gr.skip()] * 5
        folder = result["folder"]
        return (gr.update(choices=_choices(job_of(path), "shape"), value=folder),) + show_shape(path, folder) \
            + (result.get("seed", gr.skip()),)

    def show_shape(path, folder):
        if not folder:
            return None, "", gr.update()
        job = job_of(path)
        alpha = job.export_default(folder, "alpha_mask", False) if job else False
        return shape_preview(folder), _summary(read_meta(folder)), gr.update(value=alpha)

    def run_texture(req, key, seed, steps, texture_size, faces, simplifier, normal_map, remove_hidden, alpha_mask,
                    reproject, landmarks, *opt_values, progress=gr.Progress(track_tqdm=True)):
        path, shape = of_request(req)
        job = job_of(path)
        params = TextureParams(seed=int(seed), steps=int(steps) or None, texture_size=int(texture_size),
                               faces=int(faces), simplifier=simplifier, normal_map=bool(normal_map),
                               remove_hidden=bool(remove_hidden), alpha_mask=bool(alpha_mask),
                               extra=tex_opts.values(key, opt_values))
        try:
            folder = job.run_texture(key, params, shape=shape, progress=lambda f, t: progress(f, desc=t))
        except ValueError as e:
            raise gr.Error(str(e))
        if reproject:
            progress(0.95, desc="Reprojecting the photo")
            job.run_post("reproject", texture=folder, landmarks=bool(landmarks))
        return {"job": path, "folder": str(folder)}

    def finish_texture(path, result):
        if not arrived(path, result):
            return [gr.skip()] * 4
        folder = result["folder"]
        return (gr.update(choices=_choices(job_of(path), "texture"), value=folder),) + show_texture(folder)

    def show_texture(folder):
        if not folder:
            return None, None, ""
        folder = Path(folder)
        glb, text = folder / "model.glb", _summary(read_meta(folder))
        post = folder / "post" / "reproject"
        if (post / "model.glb").exists():
            glb, meta = post / "model.glb", read_meta(post)
            info = meta.get("info") or {}
            text += "\n\n" + ("**Photo reprojected.** " if info.get("applied") else "**Photo not reprojected:** ") \
                + str(info.get("reason", "")) + f" ({meta.get('seconds', '?')} s)"
        return str(glb), str(glb), text

    def texturer_changed(key):
        return tex_opts.show(key)

    bg_keys = {s.key for s in bg_specs}

    def shape_changed(key):
        """The shape model's options, and its preferred background model pre-selected in stage 1 (if listed)."""
        pref = next((s.preferred_background for s in shape_specs if s.key == key), None)
        bg = gr.update(value=pref or bg_default) if (pref in bg_keys or not pref) \
            else gr.update()
        return [bg] + list(shape_opts.show(key))

    # ------------------------------------------------------------------ layout

    gr.Markdown("Each stage saves its result: stop, look, change model and continue from any stage. "
                "Jobs are kept in the staged output folder.")
    job_path = gr.State(None)
    bg_result, sh_result, tx_result = gr.State(None), gr.State(None), gr.State(None)   # last finished run per stage
    bg_req, sh_req, up_req, tx_req = (gr.Textbox(visible=False) for _ in range(4))     # what the run sent works on
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(label="Input image", type="pil", image_mode="RGBA", height=260)
            with gr.Row():
                new = gr.Button("New job", visible=False)     # only with a job open: the first run creates the job
                jobs = gr.Dropdown(list_jobs(), label="Open a job", value=None, scale=2)
        with gr.Column(scale=2):
            with gr.Group():
                gr.Markdown("### 1 · Background removal")
                with gr.Row():
                    bg_model = model_menu("background", bg_default)
                    bg_run = gr.Button("Remove background", variant="primary", scale=0)
                bg_pick = gr.Dropdown([], label="Result used by stage 2")
                with gr.Row():                 # alone in a row: directly in the group it gets a thick border
                    bg_view = gr.Image(label="Cut-out", height=220, interactive=False)
                bg_stats = gr.Markdown(elem_classes="stats")

    with gr.Group():
        gr.Markdown("### 2 · Shape")
        with gr.Row():
            with gr.Column(scale=1):
                sh_model = model_menu("shape", shape_default)
                with gr.Row():
                    sh_seed = gr.Number(value=42, precision=0, label="Seed", minimum=0, maximum=MAX_SEED)
                    sh_random = gr.Checkbox(value=False, label="Random seed")
                sh_steps = gr.Slider(0, 100, value=0, step=1, label="Sampling steps (0 = the model's default)")
                shape_opts = OptionPanel(shape_specs, shape_default)
                sh_run = gr.Button("Generate shape", variant="primary")
                sh_upload = gr.File(label="…or upload a mesh (.glb, .obj, .ply)", file_types=[".glb", ".obj", ".ply"])
                sh_pick = gr.Dropdown([], label="Shape used by stage 3")
            with gr.Column(scale=2):
                sh_view = gr.Model3D(label="Shape (preview)", height=420, display_mode="solid",
                                     clear_color=(0.1, 0.1, 0.11, 1.0))
                sh_stats = gr.Markdown(elem_classes="stats")

    with gr.Group():
        gr.Markdown("### 3 · Texture and export")
        with gr.Row():
            with gr.Column(scale=1):
                tx_model = model_menu("texture", tex_default, info="Native TRELLIS.2 needs a TRELLIS.2 shape; "
                                                                    "the other works on any mesh")
                with gr.Row():
                    tx_seed = gr.Number(value=42, precision=0, label="Seed", minimum=0, maximum=MAX_SEED,
                                        info="Native: same seed as the shape = the normal mode's result")
                    tx_steps = gr.Slider(0, 100, value=0, step=1, label="Sampling steps (0 = default)")
                tx_size = gr.Radio([1024, 2048, 4096], value=2048, label="Texture size")
                tx_faces = gr.Slider(5_000, 1_000_000, value=500_000, step=5_000, label="Target faces")
                tx_simpl = gr.Radio([("Auto", "auto"), ("CuMesh", "cumesh"), ("meshoptimizer", "meshopt")],
                                    value="auto", label="Final simplification")
                with gr.Row():
                    tx_normal = gr.Checkbox(value=True, label="Bake normal map")
                    tx_hidden = gr.Checkbox(value=True, label="Drop hidden inner surface")
                tx_alpha = gr.Checkbox(value=False, label="Remove transparent backdrops",
                                       info="Transparent texels become cut-outs (glTF alpha mask, cutoff 0.1) instead "
                                            "of black planes in viewers; may also remove very transparent glass. "
                                            "The default follows the shape's model.")
                tex_opts = OptionPanel(tex_specs, tex_default)
                with gr.Accordion("Photo reprojection (experimental, off by default)", open=False):
                    tx_reproj = gr.Checkbox(value=False, label="Project the photo onto the front",
                                            info="Sharper front detail where the shape matches the photo; the photo's "
                                                 "lighting goes into the texture. Skipped when the camera fit is unsure.",
                                            interactive="reproject" in post_specs)
                    tx_lm = gr.Checkbox(value=False, label="Align faces with landmarks (MediaPipe, Apache-2.0)",
                                        interactive=landmarks_ready,
                                        info=None if landmarks_ready else "Not installed: run tools/setup_landmarks.sh")
                tx_run = gr.Button("Texture and export", variant="primary")
                tx_pick = gr.Dropdown([], label="Results")
            with gr.Column(scale=2):
                tx_view = gr.Model3D(label="Result", height=480, display_mode="solid",
                                     clear_color=(0.92, 0.92, 0.92, 1.0))
                tx_file = gr.File(label="Download GLB", interactive=False)
                tx_stats = gr.Markdown(elem_classes="stats")

    # "multiple": with the default ("once") a run of a new job would be dropped while the old job's is still going
    gpu = dict(concurrency_id="gpu", concurrency_limit=1, trigger_mode="multiple")
    quiet = dict(show_progress="hidden")
    tab = [job_path, jobs, new, image, bg_pick, sh_pick, tx_pick, sh_upload, bg_run, sh_run, tx_run]
    new.click(new_job, None, tab)
    jobs.input(open_job, [jobs], tab)
    gr.on([image.input, image.clear], detach_job, [job_path], tab, queue=False)

    # click -> check of the models (the download window, if needed) -> start_* -> run_* -> finish_* (downloads_ui.py)
    def chain(button, start, start_io, run, run_io, view, finish, finish_io):
        def events(event, **names):
            started = event.success(start, *start_io, trigger_mode="multiple", **names, **quiet)
            started.failure(enable, None, [button], api_name=False, **quiet)
            done = started.success(run, *run_io, show_progress_on=[view], **names, **gpu)
            done.success(finish, *finish_io, **names, **quiet)
            done.then(enable, None, [button], api_name=False, **quiet)
        return events

    window.guard(bg_run, need_background, [job_path, image, bg_model], chain(
        bg_run, start_background, ([job_path, image], [bg_req, job_path, jobs, new, bg_run]),
        run_background, ([bg_req, bg_model], [bg_result]), bg_view,
        finish_background, ([job_path, bg_result], [bg_pick, bg_view, bg_stats])), shown)
    bg_pick.change(show_background, [bg_pick], [bg_view, bg_stats])

    sh_model.change(shape_changed, [sh_model], [bg_model] + shape_opts.widgets)
    window.guard(sh_run, need_shape, [job_path, bg_pick, sh_model], chain(
        sh_run, start_shape, ([job_path, bg_pick], [sh_req, sh_run]),
        run_shape, ([sh_req, sh_model, sh_seed, sh_random, sh_steps] + shape_opts.widgets, [sh_result]), sh_view,
        finish_shape, ([job_path, sh_result], [sh_pick, sh_view, sh_stats, tx_alpha, sh_seed])), shown)
    start = sh_upload.upload(start_upload, [job_path, image, sh_upload], [up_req, job_path, jobs, new], **quiet)
    run = start.success(upload_mesh, [up_req, sh_upload], [sh_result], show_progress_on=[sh_view], **gpu)
    run.success(finish_shape, [job_path, sh_result], [sh_pick, sh_view, sh_stats, tx_alpha, sh_seed],
                api_name="finish_upload", **quiet)
    sh_pick.change(show_shape, [job_path, sh_pick], [sh_view, sh_stats, tx_alpha])

    tx_model.change(texturer_changed, [tx_model], tex_opts.widgets)
    window.guard(tx_run, need_texture, [job_path, sh_pick, tx_model] + tex_opts.widgets, chain(
        tx_run, start_texture, ([job_path, sh_pick], [tx_req, tx_run]),
        run_texture, ([tx_req, tx_model, tx_seed, tx_steps, tx_size, tx_faces, tx_simpl, tx_normal, tx_hidden, tx_alpha,
                       tx_reproj, tx_lm] + tex_opts.widgets, [tx_result]), tx_view,
        finish_texture, ([job_path, tx_result], [tx_pick, tx_view, tx_file, tx_stats])), shown)
    tx_pick.change(show_texture, [tx_pick], [tx_view, tx_file, tx_stats])
    # the list above was made when the server started: opening the tab brings the current one (app.py)
    return lambda: gr.update(choices=list_jobs()), jobs, shown
