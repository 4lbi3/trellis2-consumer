"""Staged tab of the web UI: background removal -> shape -> texture (+ photo reprojection), each phase in its own tab
with its input, its model and settings, its output and the catalogue of the open job's results, so a job can stop, be
inspected, switch model and resume from any phase.

Models come from the registry (stages/, docs/MODEL_REGISTRY.md), all of them: weights still to download are offered when
a run starts (downloads_ui.py). Jobs are folders under the staged output directory (layout in stages/artifacts.py).
"""
import base64
import hashlib
import io
import json
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
from PIL import Image

from downloads_ui import Menu, refresh
from engine import MESHOPT_MAX_FACES, InputImageError
from stages.artifacts import Job, meta_ref, read_meta, shape_preview, texture_models, thumbnail
from stages.registry import ShapeParams, TextureParams

MAX_SEED = 2**31 - 1


PHASES = (("background", "1 · Background"), ("shape", "2 · Shape"), ("texture", "3 · Texture and export"))
# The phases are a radio group that looks like tabs (cards with a picture), and three columns: this style sheet shows
# the checked one, without a trip to the server. Gradio 6.15's own tabs, inside the Staged tab, put the page in a loop
# (Svelte's effect_update_depth_exceeded). The second line and the picture of a card come from _card.
CSS = """
#phases .wrap { display: flex; flex-wrap: nowrap; gap: 10px; }
#phases label { flex: 1 1 0; min-width: 0; height: 84px; display: block; padding: 14px 12px 12px 88px; cursor: pointer;
    border: 2px solid var(--border-color-primary); border-radius: 8px; overflow: hidden;
    background: var(--block-background-fill) 10px center / 64px 60px no-repeat; }
#phases label:has(input:checked) { border-color: var(--color-accent); }
#phases label:has(input:focus-visible) { outline: 2px solid var(--color-accent); outline-offset: 2px; }
#phases label input { position: absolute; opacity: 0; }
#phases label span { margin: 0; font-size: 17px; font-weight: 600; }
#phases label span, #phases label::after { display: block; white-space: nowrap; overflow: hidden;
    text-overflow: ellipsis; }
#phases label::after { content: "Nothing yet"; margin-top: 4px; font-size: 14px;
    color: var(--body-text-color-subdued); }
.phase { display: none !important; }
#staged:has(#phases input[value="background"]:checked) .phase-background,
#staged:has(#phases input[value="shape"]:checked) .phase-shape,
#staged:has(#phases input[value="texture"]:checked) .phase-texture { display: flex !important; }
.phase-card, .model-options { display: none !important; }
/* the catalogues: as high as their pictures, with the whole caption under each */
.catalogue .gallery-container, .catalogue .grid-wrap { height: auto !important; min-height: 0 !important;
    max-height: 520px; }
.catalogue .grid-container { grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)) !important;
    grid-auto-rows: auto !important; padding-top: 32px !important; }
.catalogue .gallery-item, .catalogue button.thumbnail-item { height: auto !important; aspect-ratio: auto !important;
    width: 100%; }
.catalogue button.thumbnail-item { display: flex; flex-direction: column; }
.catalogue button.thumbnail-item img { width: 100%; height: 120px; object-fit: contain; }
.catalogue .caption-label { position: static; width: 100%; max-width: none; padding: 6px 8px; border: 0;
    border-radius: 0; text-align: left; white-space: normal; overflow: visible; opacity: 1; }
@media (max-width: 760px) {
  #phases .wrap { flex-direction: column; }
  #phases label { flex: none; height: 62px; padding: 8px 12px 8px 72px; background-size: 52px 46px; }
}
"""


# texturers shown as one entry of the texture phase: two ways of the same model. Which one runs depends on the mesh
TEXTURER_GROUPS = {"trellis2": "TRELLIS.2", "trellis2_mesh": "TRELLIS.2"}


RECOMMENDED_NOTE = "Choosing a model sets its recommended values. Your changes stay until you choose another one."
GENERATED_NOTE = ("This result of Generate kept no shape. \"Generate shape\" makes it again with the same settings, "
                  "background removal included (a few minutes); then the texture phase can change the rest.")
TEXTURE_FIELDS = ("steps", "texture_size", "faces", "simplifier", "normal_map", "remove_hidden")


def recommended_texture(registry, texturer, shape_model):
    """The recommended texture and export settings for `texturer` on a mesh of `shape_model` (both registry keys; the
    second may be None or not a model, e.g. an external mesh): those of the texturer, and "remove transparent backdrops"
    of the model that made the mesh. The one source of Generate and of the Staged tab."""
    shape = registry.specs["shape"].get(shape_model)
    values = {name: registry.get("texture", texturer).recommended.get(name, gr.skip()) for name in TEXTURE_FIELDS}
    return {**values, "alpha_mask": shape.export_defaults.get("alpha_mask", False) if shape else False}


def generated(job):
    """The settings of a TRELLIS.2 run of Generate, from its report; None when `job` is not its folder. Those runs save
    no shape: the Staged tab makes it again from the photo."""
    try:
        params = json.loads((Path(job) / "report.json").read_text())["params"]
        return params if params["pipeline"] and (Path(job) / "input.png").exists() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _faces(n):
    return f"{n / 1e6:.2f}M faces" if n >= 1e5 else f"{n} faces"


def caption(folder):
    """A result in a few words: model, seed, faces."""
    meta = read_meta(folder)
    p = meta.get("params") or {}
    bits = [(meta.get("label") or meta.get("model", "?")).split(" — ")[0].split(" (")[0]]
    if p.get("source"):
        bits.append(str(p["source"]))
    if "seed" in p:
        bits.append(f"seed {p['seed']}")
    if meta.get("faces"):
        bits.append(_faces(meta["faces"]))
    if meta.get("stage") == "texture":
        bits.append(f"{p.get('faces') or 0:,} faces target, texture {p.get('texture_size', '?')}")
    return " · ".join(bits)


def ref(path):
    """A short name of a result's file or folder, the same at every listing: the end of its caption, so that no two
    pictures of a list share a caption even when model, seed and settings are the same (see `clicked`)."""
    return "#" + hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:8]


def clicked(event, captions):
    """The index of the picture of a gallery's click, found by its caption (unique, `ref`): where it was clicked, or
    where the list has moved it since the page sent the click; None when it is no longer in the list."""
    i, value = event.index, event.value if isinstance(event.value, dict) else {}
    name = value.get("caption")
    if isinstance(i, int) and 0 <= i < len(captions) and captions[i] == name:
        return i
    places = [j for j, text in enumerate(captions) if text == name]
    return places[0] if len(places) == 1 else None


def versions(folder):
    """The post-processed versions of a texture result (`<folder>/post/<model>[-<n>]`), newest first."""
    found = [p for p in Path(folder).glob("post/*") if (p / "model.glb").exists() and (p / "meta.json").exists()]
    return sorted(found, key=lambda p: (p / "meta.json").stat().st_mtime, reverse=True)


def post_note(meta, bold=False):
    """What a post-process did to a texture, from its meta.json: applied, or skipped (its GLB is then a copy of the
    original). `bold`: the line of the result's details, with the reason of a skip and the seconds."""
    info = meta.get("info") or {}
    applied = bool(info.get("applied"))
    if meta.get("model") == "reproject":
        text = "photo reprojected" if applied else "photo not reprojected"
    else:
        text = f"{meta.get('label') or meta.get('model', '?')} {'applied' if applied else 'not applied'}"
    if (meta.get("params") or {}).get("landmarks"):
        text += " (face landmarks)"
    if not bold:
        return text
    text = text[0].upper() + text[1:]
    return (f"**{text}.**" if applied else f"**{text}:** {info.get('reason', '')}") + f" ({meta.get('seconds', '?')} s)"


def _short(folder):
    """Model and seed only, for the cards."""
    meta = read_meta(folder)
    seed = (meta.get("params") or {}).get("seed")
    return (meta.get("label") or meta.get("model", "?")).split(" — ")[0].split(" (")[0] \
        + (f", seed {seed}" if seed is not None else "")


def headline(meta):
    """What a result is, in full: model, seconds, peaks, warnings, parameters used."""
    if not meta:
        return ""
    lines = [f"**{meta.get('label', meta.get('model'))}** · {meta.get('seconds', '?')} s"
             + (f" · {_faces(meta['faces'])}" if meta.get("faces") else "")
             + (f" · GPU reserved peak {meta['reserved_peak_gib']} GiB" if meta.get("reserved_peak_gib") else "")
             + (f" · device peak {meta['device_peak_gib']} GiB" if meta.get("device_peak_gib") else "")
             + (f" · RSS peak {meta['max_rss_gib']} GiB" if meta.get("max_rss_gib") else "")]
    lines += [f"⚠ {w}" for w in meta.get("warnings") or []]
    info = meta.get("info") or {}
    shown = {k: v for k, v in info.items() if k not in ("log", "camera") and not isinstance(v, (dict, list))}
    if shown:
        lines.append(" · ".join(f"{k} {v}" for k, v in shown.items()))
    return "\n\n".join(lines)


def _table(meta):
    if not meta.get("stages"):
        return "Nothing recorded."
    lines = ["| Step | Seconds | GPU peak (GiB) | Device peak (GiB) | RSS (GiB) |", "|---|---|---|---|---|"]
    for r in meta["stages"]:
        lines.append(f"| {r['stage']} | {r['seconds']} | {r['peak_alloc_gib']} | {r.get('device_peak_gib', '')} "
                     f"| {r['rss_now_gib']} |")
    return "\n".join(lines)


def _card(phase, folder, text):
    """The picture and second line of a phase's tab, as a style sheet (a radio button holds only a label)."""
    tab = f'#phases label:has(input[value="{phase}"])'
    png, css = thumbnail(folder) if folder else None, ""
    if png:
        image, data = Image.open(png).convert("RGBA"), io.BytesIO()
        image.thumbnail((128, 120))
        image.save(data, "PNG")
        url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
        css = f"{tab} {{ background-image: url({url}) !important; }}"
    quoted = "".join(c if c.isalnum() or c in " .,·-()" else f"\\{ord(c):x} " for c in text)
    # !important: Gradio puts a prefix on the selectors of launch(css=...), which makes them win otherwise
    return f'<style>{css} {tab}::after {{ content: "{quoted}" !important; }}</style>'


def _option_widget(opt):
    label = opt.label or opt.name
    if isinstance(opt.default, bool):
        return gr.Checkbox(value=opt.default, label=label, info=opt.info or None)
    if opt.choices:
        return gr.Radio(list(opt.choices), value=opt.default, label=label, info=opt.info or None)
    if isinstance(opt.default, (int, float)) and opt.minimum is not None and opt.maximum is not None:
        step = 1 if isinstance(opt.default, int) else (opt.maximum - opt.minimum) / 100
        return gr.Slider(opt.minimum, opt.maximum, value=opt.default, step=step, label=label, info=opt.info or None)
    if isinstance(opt.default, (int, float)):
        return gr.Number(value=opt.default, label=label, info=opt.info or None)
    return gr.Textbox(value=str(opt.default), label=label, info=opt.info or None)


class OptionPanel:
    """One widget per option of every model of a phase; only the selected model's are shown, by a style sheet: Gradio
    6.15 may leave a component hidden when it is told "not visible" and then "visible"."""

    def __init__(self, stage, specs, selected):
        self.stage, self.specs, self.slots = stage, specs, []     # slots: (model key, option name, widget)
        self.sheet = gr.HTML(self.show(selected), elem_classes="phase-card")
        for spec in specs:
            if spec.options:
                with gr.Column(elem_classes=["model-options", f"options-{stage}-{spec.key}"]):
                    for opt in spec.options:
                        self.slots.append((spec.key, opt.name, _option_widget(opt)))

    @property
    def widgets(self):
        return [w for _, _, w in self.slots]

    def values(self, key, values):
        return {name: v for (k, name, _), v in zip(self.slots, values) if k == key}

    def defaults(self, key):
        """An update per widget: the options of the model `key` as declared, the others as they are."""
        declared = {(spec.key, o.name): o.default for spec in self.specs for o in spec.options}
        return [gr.update(value=declared[k, name]) if k == key else gr.skip() for k, name, _ in self.slots]

    def saved(self, key, extra):
        """The same with the values of a saved result over the declared ones."""
        return [gr.update(value=extra[name]) if k == key and name in extra else update
                for (k, name, _), update in zip(self.slots, self.defaults(key))]

    def show(self, key):
        """The sheet's content that shows the options of the model `key`."""
        return f"<style>#staged .options-{self.stage}-{key} {{ display: flex !important; }}</style>"


def build_staged_tab(registry, runtime, jobs_root, window, landmarks_ready, other_roots=()):
    """`other_roots`: more folders whose jobs can be opened here (Generate's, with the same layout for some models)."""
    jobs_root = Path(jobs_root)
    roots = [jobs_root.resolve()] + [Path(r).resolve() for r in other_roots]
    jobs_root.mkdir(parents=True, exist_ok=True)
    bg_specs = registry.list("background", only_available=False)
    shape_specs = registry.list("shape", only_available=False)
    tex_specs = registry.list("texture", only_available=False)
    menus = {stage: Menu(window.models, [(s.label, s.key, [(stage, s.key)]) for s in specs])
             for stage, specs in (("background", bg_specs), ("shape", shape_specs))}
    post_specs = {s.key: s for s in registry.list("post")}
    # the first that can run here, else the stage default (shown as not available): its settings fill the page
    bg_default, shape_default = (menus[s].read()[2] or registry.default(s).key for s in ("background", "shape"))

    shown = []                                # (dropdown, its Menu)

    def model_menu(stage, default, **kwargs):
        """The stage's model dropdown, with a note on the models that cannot run here."""
        choices, notes, _ = menus[stage].read()
        menu = gr.Dropdown(choices, value=default, label="Model", **kwargs)
        shown.append((menu, menus[stage]))
        if notes:
            gr.Markdown(notes, elem_classes="dl-note")
        return menu

    # ------------------------------------------------------------------ the texturers for a mesh

    def texturers(folder):
        """{entry: {"state": spec, "mesh": spec}} for the mesh `folder` (None: any mesh): the texturer that continues
        from the mesh's saved state and the one that works on any mesh, when the entry has them. State first."""
        fmt, entries = read_meta(folder).get("state_format") if folder else None, {}
        for spec in tex_specs:
            ways = entries.setdefault(TEXTURER_GROUPS.get(spec.key, spec.label), {})
            if spec.accepts_states and (not folder or fmt in spec.accepts_states):
                ways.setdefault("state", spec)
            if spec.accepts_external_mesh:
                ways.setdefault("mesh", spec)
        return dict(sorted(((k, w) for k, w in entries.items() if w), key=lambda e: "state" not in e[1]))

    def way_of(ways, again):
        return ways["mesh"] if "mesh" in ways and (again or "state" not in ways) else ways["state"]

    def texturer_menu(folder):
        return Menu(window.models, [(entry, entry, texture_models(registry, way_of(ways, False).key, folder))
                                    for entry, ways in texturers(folder).items()])

    def texturer_labels(folder):
        return gr.update(choices=texturer_menu(folder).read()[0])

    def choose_texturer(folder, entry, again):
        """The registry key that `entry` runs on this mesh, with the line that says why, and that texturer's options."""
        ways = texturers(folder)[entry]
        spec, both = way_of(ways, again), len(ways) == 2
        if not folder:
            line = ""
        elif spec is ways.get("state"):
            line = "Continues from this mesh's saved state" \
                + (": same seed and options, same GLB as Generate." if entry == "TRELLIS.2" else ".")
        elif both:
            line = "Encodes the mesh again, instead of continuing from its saved state."
        else:
            line = "Encodes the mesh: it has no saved state that this model can continue from."
        again = gr.update(interactive=bool(folder) and both, value=bool(again) and both)
        return {tx_key: spec.key, tx_way: line, tx_again: again, tex_opts.sheet: tex_opts.show(spec.key)}

    def offer_texturers(folder):
        """The entries that work on this mesh, the one that continues from its state chosen."""
        choices, notes, ready = texturer_menu(folder).read()
        entry = next(iter(texturers(folder)), None) if folder else ready or next(iter(texturers(None)), None)
        return {tx_model: gr.update(choices=choices, value=entry), tx_note: notes,
                **choose_texturer(folder, entry, False)}

    def job_of(path):
        return Job(path, registry, runtime) if path else None

    def title(path):
        """The open job by its day and hour (the name of its folder), or that there is none."""
        if not path:
            return "**No job open.** The first run on an image creates it."
        try:
            made = datetime.strptime(Path(path).name[:15], "%Y%m%d-%H%M%S").strftime("%d %b, %H:%M:%S").lstrip("0")
        except ValueError:
            made = Path(path).name
        return f"**Open job:** {made}"

    # ------------------------------------------------------------------ what the page shows
    # Every phase has the result shown (its catalogue's choice) and the one the next phase uses; a new result is both.
    # These functions return {component: value}: the outputs they do not name stay as they are.

    def catalogue(path, stage, shown_folder, used, tag):
        """The gallery's update and the folders behind its pictures."""
        job = job_of(path)
        folders = [str(f) for f in job.artifacts(stage)] if job else []
        items = [(thumbnail(f) or Image.new("RGB", (64, 64), (60, 60, 60)),
                  caption(f) + (f" · {tag}" if f == used else "") + f" · {ref(f)}") for f in folders]
        chosen = folders.index(shown_folder) if shown_folder in folders else None
        return gr.update(value=items, selected_index=chosen), [[f, text] for f, (_, text) in zip(folders, items)]

    def view_background(folder):
        meta = read_meta(folder) if folder else {}
        return {bg_shown: folder, bg_view: str(Path(folder) / "rgba.png") if folder else None,
                bg_info: headline(meta), bg_stats: _table(meta), bg_use: gr.update(interactive=bool(folder))}

    def view_shape(folder):
        meta = read_meta(folder) if folder else {}
        return {sh_shown: folder, sh_view: shape_preview(folder) if folder else None,
                sh_info: headline(meta), sh_stats: _table(meta), sh_use: gr.update(interactive=bool(folder))}

    def view_texture(folder, file=None):
        """A texture result: the GLB `file` of it (the original or a post-processed version), by default the newest
        post-processed version if there is one, as before versions could be chosen."""
        if not folder:
            return {tx_shown: None, tx_view: None, tx_file: None, tx_info: "", tx_stats: _table({})}
        folder, meta = Path(folder), read_meta(folder)
        newer = versions(folder)
        glb, text = folder / "model.glb", headline(meta)
        if file and Path(file).resolve().parent in [folder.resolve()] + [p.resolve() for p in newer]:
            glb = Path(file)
        elif not file and newer:
            glb = newer[0] / "model.glb"
        if glb.parent.resolve() != folder.resolve():
            text += "\n\n" + post_note(read_meta(glb.parent), bold=True)
        elif newer:
            text += "\n\n**Original texture**, without post-processing (History lists the processed versions too)."
        return {tx_shown: str(folder), tx_view: str(glb), tx_file: str(glb), tx_info: text, tx_stats: _table(meta)}

    def use_background(path, folder):
        """The cut-out that the shape phase starts from."""
        gallery, folders = catalogue(path, "background", folder, folder, "used by Shape")
        return {bg_used: folder, bg_gallery: gallery, bg_items: folders,
                sh_input: str(Path(folder) / "rgba.png") if folder else None,
                sh_from: caption(folder) if folder else "Remove the background first.",
                bg_card: _card("background", folder, _short(folder) if folder else "Nothing yet")}

    def use_shape(path, folder):
        """The mesh that the texture phase starts from; "remove transparent backdrops" follows the model of the mesh."""
        gallery, folders = catalogue(path, "shape", folder, folder, "used by Texture")
        n = len(folders)
        return {sh_used: folder, sh_gallery: gallery, sh_items: folders,
                tx_input: shape_preview(folder) if folder else None,
                tx_from: caption(folder) if folder else "Generate a shape first, or use an external mesh.",
                tx_alpha: gr.update(value=job_of(path).export_default(folder, "alpha_mask", False)) if folder
                else gr.skip(), **offer_texturers(folder),
                sh_card: _card("shape", folder, f"{n} mesh{'es' if n > 1 else ''}" if n else "Nothing yet")}

    def list_textures(path, folder):
        gallery, folders = catalogue(path, "texture", folder, None, "")
        return {tx_gallery: gallery, tx_items: folders,
                tx_card: _card("texture", folder, _short(folder) if folder else "Nothing yet")}

    def job_view(path, keep_image=False, chosen=None, texture_file=None):
        """The whole page for a job: every phase's newest result (or that of `chosen`), all empty with path None. The
        run buttons work again (a run in progress elsewhere goes on). `texture_file`: the GLB of the texture result
        to show (see view_texture)."""
        job = job_of(path)
        newest = {s: str(job.latest(s)) if job and job.latest(s) else None for s, _ in PHASES} | (chosen or {})
        page = {job_path: path, job_name: title(path),
                new: gr.update(visible=job is not None), bg_run: gr.update(interactive=True),
                sh_run: gr.update(interactive=True), tx_run: gr.update(interactive=True)}
        if not keep_image:
            page[image] = str(job.root / "input.png") if job else None
        return {**page, **view_background(newest["background"]), **use_background(path, newest["background"]),
                **view_shape(newest["shape"]), **use_shape(path, newest["shape"]),
                **view_texture(newest["texture"], texture_file), **list_textures(path, newest["texture"])}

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
        if job.parent not in roots or (source and job not in Path(source).resolve().parents):
            raise gr.Error("Not a job of this folder.")       # the text comes from the browser
        return path, source

    def new_job():
        return job_view(None)

    def open_result(target):
        """A result of History: its job, with it shown, the results it was made from as the inputs before it, and the
        settings of each. `target`: the file chosen in History, inside the result's folder (a texture's GLB: the
        original or a post-processed version), or the folder. A job of Generate without results of the phases
        (`target` is the job): see open_generated."""
        target = Path(target).resolve()
        if target.parent in roots and generated(target):
            return open_generated(target)
        folder = next((f for f in (target, *target.parents) if len(f.parents) > 2 and f.parents[2] in roots), None)
        if folder is None or folder.parent.name not in dict(PHASES) or not (folder / "meta.json").exists():
            raise gr.Error("Not a result of a job.")
        job, phase = folder.parents[1], folder.parent.name
        file = str(target) if phase == "texture" and target.suffix == ".glb" else None
        chosen = {phase: str(folder)}
        if phase == "texture":
            chosen["shape"] = before(job, folder, "parent")
            chosen["background"] = before(job, folder, "background")
        elif phase == "shape":
            chosen["background"] = before(job, folder, "parent")
        chosen = {k: v for k, v in chosen.items() if v}
        page = job_view(str(job), chosen=chosen, texture_file=file)
        return {**page, **settings(results_of(page)), landing: phase}

    def results_of(page):
        return {"background": page[bg_used], "shape": page[sh_used], "texture": page[tx_shown],
                "texture_file": page[tx_file]}

    def open_generated(folder):
        """A TRELLIS.2 job of Generate with the settings of its report: in the shape phase until its shape is made
        again, then with what was made since."""
        p, page = generated(folder), job_view(str(folder))
        faces = p.get("decimation") or 0
        if p.get("simplifier") == ("meshopt" if faces <= MESHOPT_MAX_FACES else "cumesh"):
            p["simplifier"] = "auto"           # the report has what "auto" chose for those faces
        results = results_of(page)
        page.update(settings(results))
        steps = p.get("steps") or registry.default("texture").recommended.get("steps", 0)
        key = f"trellis2_{p['pipeline']}"
        if not results["shape"] and key in registry.specs["shape"]:
            page.update(shape_settings(key, {"seed": p.get("seed"), "steps": steps}))
            page[sh_from] = GENERATED_NOTE
        if not results["texture"]:
            page.update(texture_settings(results["shape"], registry.default("texture").key, {
                "simplifier": "auto", "alpha_mask": False, **p, "faces": p.get("decimation"), "steps": steps,
                "export_device": export_device(p)}, steps))
        return {**page, landing: "texture" if results["shape"] else "shape"}

    def export_device(used):
        """The export device of a saved result: its own setting, else what its export used (the report of Generate,
        the "info" of a texture saved before the setting existed: always the GPU then)."""
        return used.get("export_device") or ("cpu" if used.get("texture_fill") == "telea" else "gpu")

    def before(job, folder, name):
        """The folder of the result that `folder` was made from, as its meta.json names it."""
        path = meta_ref(job, read_meta(folder), name)
        return str(path) if path and (path / "meta.json").exists() else None

    def settings(results):
        """The settings that made the results {phase: folder}, as far as their models are registered here. The States
        keep the recommended values from taking their place."""
        page = {}
        meta = {phase: read_meta(results[phase]) if results[phase] else {} for phase, _ in PHASES}
        params = {phase: m.get("params") or {} for phase, m in meta.items()}
        if meta["background"].get("model") in registry.specs["background"]:
            page[bg_model] = meta["background"]["model"]
        if meta["shape"].get("model") in registry.specs["shape"]:
            page.update(shape_settings(meta["shape"]["model"], params["shape"]))
        if meta["texture"]:
            info = meta["texture"].get("info") or {}
            steps = params["texture"].get("steps") or info.get("steps") or 0
            p = {**params["texture"], "export_device": export_device({**info, **params["texture"]})}
            page.update(texture_settings(results["shape"], meta["texture"].get("model"), p, steps))
            # the version shown: the original (no post-process) or a post-process with its own settings
            shown = Path(results["texture_file"]).parent.resolve() if results.get("texture_file") else None
            post = read_meta(shown) if shown and shown != Path(results["texture"]).resolve() else {}
            page[tx_reproj] = post.get("model") == "reproject"
            page[tx_lm] = bool(page[tx_reproj] and (post.get("params") or {}).get("landmarks"))
        return page

    def shape_settings(key, p):
        return {sh_model: key, sh_applied: key, sh_seed: p.get("seed", 42), sh_random: False,
                sh_steps: p.get("steps") or registry.get("shape", key).recommended.get("steps", 0),
                shape_opts.sheet: shape_opts.show(key),
                **dict(zip(shape_opts.widgets, shape_opts.saved(key, p.get("extra") or {})))}

    def texture_settings(mesh, key, p, steps):
        """`p`: fields of TextureParams (those missing stay as they are). Nothing if `key` does not work on the mesh."""
        entry = next((e for e, ways in texturers(mesh).items() if key in [w.key for w in ways.values()]), None)
        if not entry:
            return {}
        again = way_of(texturers(mesh)[entry], False).key != key
        fields = ((tx_size, "texture_size"), (tx_faces, "faces"), (tx_simpl, "simplifier"), (tx_normal, "normal_map"),
                  (tx_hidden, "remove_hidden"), (tx_alpha, "alpha_mask"), (tx_export, "export_device"))
        return {tx_model: entry, **choose_texturer(mesh, entry, again), tx_applied: [key, steps],
                tx_seed: p.get("seed", 42), tx_steps: steps,
                **{widget: p[name] for widget, name in fields if p.get(name) is not None},
                **dict(zip(tex_opts.widgets, tex_opts.saved(key, p.get("extra") or {})))}

    def detach_job(path):
        """The user changed or removed the input image: the open job belongs to the old one, so it is closed (it
        stays in the list) and the stages are emptied."""
        if not path:
            return {job_path: gr.skip()}
        gr.Info("The image changed, so the open job was closed. It stays in the list.")
        return job_view(None, keep_image=True)

    def ensure_job(path, image):
        if path:
            return path
        if image is None:
            raise gr.Error("Upload an image first (1 · Background).")
        return str(Job.create(jobs_root, image, registry, runtime).root)

    # what each run button needs, checked before start_* (downloads_ui.py); the errors are those of start_*
    def need_background(path, image, key):
        if not path and image is None:
            raise gr.Error("Upload an image first.")
        return [("background", key)], None

    def need_shape(path, background, key):
        start_shape(path, background)
        return ([] if background else [("background", registry.default("background").key)]) + [("shape", key)], None

    def need_texture(path, shape, key, *opt_values):
        start_texture(path, shape)
        spec, fmt = registry.get("texture", key), read_meta(shape).get("state_format")
        if not spec.accepts_external_mesh and fmt not in spec.accepts_states:
            raise gr.Error(f"{spec.label} needs a shape made by its own model; choose another model for this one.")
        return texture_models(registry, key, shape), {key: tex_opts.values(key, opt_values)}

    def start_background(path, image):
        path = ensure_job(path, image)
        return request(path), path, title(path), gr.update(visible=True), gr.update(interactive=False)

    def start_upload(path, image, file):
        if file is None:
            raise gr.Error("Choose a mesh file (.glb, .obj, .ply).")
        path = ensure_job(path, image)
        return request(path), path, title(path), gr.update(visible=True)

    def start_shape(path, background):
        if not path or not (background or generated(path)):
            raise gr.Error("Remove the background first (1 · Background).")
        return request(path, background), gr.update(interactive=False)

    def start_texture(path, shape):
        if not path or not shape:
            raise gr.Error("Generate a shape first (2 · Shape), or use an external mesh.")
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
            return {job_path: gr.skip()}
        return {**view_background(result["folder"]), **use_background(path, result["folder"])}

    def run_shape(req, key, seed, randomize, steps, *opt_values, progress=gr.Progress(track_tqdm=True)):
        path, background = of_request(req)
        if randomize:
            seed = random.randint(0, MAX_SEED)
        params = ShapeParams(seed=int(seed), steps=int(steps) or None, extra=shape_opts.values(key, opt_values))
        job, made = job_of(path), {}
        if background is None and generated(path):     # Generate's own background removal
            progress(0, desc="Removing the background")
            background = str(job.run_background(registry.default("background").key))
            made = {"background": background}
        try:
            folder = job.run_shape(key, params, background=background, progress=lambda f, t: progress(f, desc=t))
        except InputImageError as e:      # a cut-out the crop cannot use: the reason, before the shape model runs
            raise gr.Error(str(e)) from e
        return {"job": path, "folder": str(folder), "seed": int(seed), **made}

    def upload_mesh(req, file):
        path, _ = of_request(req)
        return {"job": path, "folder": str(job_of(path).add_mesh(file if isinstance(file, str) else file.name))}

    def finish_shape(path, result):
        if not arrived(path, result):
            return {job_path: gr.skip()}
        page = {**view_shape(result["folder"]), **use_shape(path, result["folder"]),
                sh_seed: result.get("seed", gr.skip())}
        if result.get("background"):           # a result of Generate made again: with its own "transparent backdrops"
            page.update({**view_background(result["background"]), **use_background(path, result["background"]),
                         tx_alpha: gr.skip()})
        return page

    def run_texture(req, key, seed, steps, texture_size, faces, simplifier, normal_map, remove_hidden, alpha_mask,
                    reproject, landmarks, *rest, progress=gr.Progress(track_tqdm=True)):
        """`rest`: the values of the texturers' options, then the export device (last: the API keeps its order)."""
        path, shape = of_request(req)
        job = job_of(path)
        opt_values, device = rest[:len(tex_opts.slots)], rest[len(tex_opts.slots):] or ("gpu",)
        params = TextureParams(seed=int(seed), steps=int(steps) or None, texture_size=int(texture_size),
                               faces=int(faces), simplifier=simplifier, normal_map=bool(normal_map),
                               remove_hidden=bool(remove_hidden), alpha_mask=bool(alpha_mask),
                               export_device=device[0] or "gpu", extra=tex_opts.values(key, opt_values))
        try:
            folder = job.run_texture(key, params, shape=shape, progress=lambda f, t: progress(f, desc=t))
        except ValueError as e:
            raise gr.Error(str(e))
        glb = folder / "model.glb"
        if reproject:
            progress(0.95, desc="Reprojecting the photo")
            glb = job.run_post("reproject", texture=folder, landmarks=bool(landmarks)) / "model.glb"
        return {"job": path, "folder": str(folder), "file": str(glb)}

    def finish_texture(path, result):
        if not arrived(path, result):
            return {job_path: gr.skip()}
        return {**view_texture(result["folder"], result.get("file")), **list_textures(path, result["folder"])}

    def pick(view):
        """A click on a catalogue's picture: shows that result; the next phase keeps the one it uses."""
        def chosen(items, event: gr.SelectData):
            i = clicked(event, [text for _, text in items])
            return {job_path: gr.skip()} if i is None else view(items[i][0])
        return chosen

    bg_keys = {s.key for s in bg_specs}

    def recommend_shape(key):
        """The recommended steps of the shape model and its options as declared."""
        return [registry.get("shape", key).recommended.get("steps", 0)] + shape_opts.defaults(key)

    def recommend_texture(folder, key, applied):
        """The recommended values of the texturer `key` on the mesh `folder`, when it is not the one they were set for
        (`applied`: [key, steps]); what the user changes stays until then. The mesh wins on two: "remove transparent
        backdrops" (its model's), and the steps when its saved state is continued (those the state was made with)."""
        meta, spec = read_meta(folder) if folder else {}, registry.get("texture", key)
        values = recommended_texture(registry, key, meta.get("model"))
        if meta.get("state_format") in spec.accepts_states:
            values["steps"] = (meta.get("info") or {}).get("steps") or values["steps"]
        steps = values["steps"] if isinstance(values["steps"], int) else None
        if applied and applied[0] == key:
            values = {"steps": values["steps"] if applied[1] != steps else gr.skip()}
            options = [gr.skip()] * len(tex_opts.slots)
        else:
            options = tex_opts.defaults(key)
        return [values.get(name, gr.skip()) for name in TEXTURE_FIELDS + ("alpha_mask",)] + options + [[key, steps]]

    def shape_changed(key, applied):
        """The shape model's options and recommended values, and its preferred background model pre-selected in phase 1
        (if listed)."""
        if key == applied:                     # set by a result of History, with its own settings
            return [gr.skip()] * (3 + len(shape_opts.slots)) + [key]
        pref = next((s.preferred_background for s in shape_specs if s.key == key), None)
        bg = gr.update(value=pref or bg_default) if (pref in bg_keys or not pref) \
            else gr.update()
        return [bg, shape_opts.show(key)] + recommend_shape(key) + [key]

    # ------------------------------------------------------------------ layout

    job_path = gr.State(None)
    bg_result, sh_result, tx_result = gr.State(None), gr.State(None), gr.State(None)   # last finished run per phase
    bg_shown, sh_shown, tx_shown = gr.State(None), gr.State(None), gr.State(None)      # the result in the viewer
    bg_used, sh_used = gr.State(None), gr.State(None)                                  # what the next phase works on
    sh_applied = gr.State(shape_default)                                               # whose settings the shape has
    bg_items, sh_items, tx_items = gr.State([]), gr.State([]), gr.State([])         # [folder, caption] of the pictures
    bg_req, sh_req, up_req, tx_req = (gr.Textbox(visible=False) for _ in range(4))     # what the run sent works on
    landing = gr.Textbox(visible=False)                                                # phase of a result of History
    bg_card, sh_card, tx_card = (gr.HTML(elem_classes="phase-card") for _ in range(3))
    with gr.Row(equal_height=False):
        job_name = gr.Markdown(title(None))
        project = gr.Button("Open project", scale=0)          # the History tab (app.py)
        new = gr.Button("New job", visible=False, scale=0)    # only with a job open: the first run creates the job

    def recommended_note(more=""):
        gr.Markdown(RECOMMENDED_NOTE + more, elem_classes="dl-note")
        return gr.Button("Set the recommended values again", size="sm")

    def results(label):
        return gr.Gallery(label=label, columns=5, fit_columns=False, height="auto", object_fit="contain",
                          allow_preview=False, interactive=False, buttons=[], elem_classes="catalogue")

    def details():
        with gr.Accordion("Time and memory per step", open=False):
            return gr.Markdown(elem_classes="stats")

    # every phase: input and settings on the left, output and the job's results on the right
    with gr.Column(elem_id="staged"):
        gr.Radio([(label, key) for key, label in PHASES], value="background", interactive=True, show_label=False,
                 container=False, elem_id="phases")
        with gr.Column(elem_classes=["phase", "phase-background"]):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    image = gr.Image(label="Input: image", type="pil", image_mode="RGBA", height=300)
                    bg_model = model_menu("background", bg_default)
                    bg_run = gr.Button("Remove background", variant="primary")
                with gr.Column(scale=2):
                    bg_view = gr.Image(label="Output: cut-out", height=520, interactive=False)
                    with gr.Row(equal_height=False):
                        bg_info = gr.Markdown(elem_classes="stats")
                        bg_use = gr.Button("Continue to Shape", scale=0, min_width=200, interactive=False)
                    bg_gallery = results("Cut-outs of this job")
                    bg_stats = details()

        with gr.Column(elem_classes=["phase", "phase-shape"]):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    sh_input = gr.Image(label="Input: cut-out", height=200, interactive=False, buttons=[])
                    sh_from = gr.Markdown("Remove the background first.", elem_classes="dl-note")
                    sh_model = model_menu("shape", shape_default)
                    with gr.Row():
                        sh_seed = gr.Number(value=42, precision=0, label="Seed", minimum=0, maximum=MAX_SEED)
                        sh_random = gr.Checkbox(value=False, label="Random seed")
                    sh_steps = gr.Slider(0, 100, value=registry.get("shape", shape_default).recommended.get("steps", 0),
                                         step=1, label="Sampling steps (0 = the model's default)")
                    shape_opts = OptionPanel("shape", shape_specs, shape_default)
                    sh_again = recommended_note()
                    sh_run = gr.Button("Generate shape", variant="primary")
                with gr.Column(scale=2):
                    sh_view = gr.Model3D(label="Output: mesh (preview)", height=460, display_mode="solid",
                                         clear_color=(0.1, 0.1, 0.11, 1.0))
                    with gr.Row(equal_height=False):
                        sh_info = gr.Markdown(elem_classes="stats")
                        sh_use = gr.Button("Use for Texture", scale=0, min_width=200, interactive=False)
                    sh_gallery = results("Meshes of this job")
                    sh_stats = details()

        with gr.Column(elem_classes=["phase", "phase-texture"]):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    tx_input = gr.Model3D(label="Input: mesh", height=240, display_mode="solid", interactive=False,
                                          clear_color=(0.1, 0.1, 0.11, 1.0))
                    tx_from = gr.Markdown("Generate a shape first, or use an external mesh.", elem_classes="dl-note")
                    sh_upload = gr.UploadButton("Use an external mesh (.glb, .obj, .ply)", size="sm",
                                                file_types=[".glb", ".obj", ".ply"])
                    choices, notes, first = texturer_menu(None).read()
                    first = first or next(iter(texturers(None)))      # none can run here: the first, not available
                    start = recommended_texture(registry, way_of(texturers(None)[first], False).key, None)
                    start = {k: v for k, v in start.items() if k != "alpha_mask" and not isinstance(v, dict)}
                    # what the recommended values were last set for: [texturer, steps]
                    tx_applied = gr.State([way_of(texturers(None)[first], False).key, start.get("steps")])
                    tx_model = gr.Dropdown(choices, value=first, label="Model", info="Those that work on this mesh")
                    tx_key = gr.Textbox(way_of(texturers(None)[first], False).key, visible=False)    # the one that runs
                    tx_way = gr.Markdown(elem_classes="dl-note")
                    tx_note = gr.Markdown(notes, elem_classes="dl-note")
                    tx_seed = gr.Number(value=42, precision=0, label="Seed", minimum=0, maximum=MAX_SEED,
                                        info="Native: same seed as the shape = the normal mode's result")
                    tx_steps = gr.Slider(0, 100, value=start.get("steps", 0), step=1,
                                         label="Sampling steps (0 = default)")
                    tx_size = gr.Radio([1024, 2048, 4096], value=start.get("texture_size", 2048), label="Texture size")
                    tx_faces = gr.Slider(5_000, 1_000_000, value=start.get("faces", 500_000), step=5_000,
                                         label="Target faces")
                    tx_simpl = gr.Radio([("Auto", "auto"), ("CuMesh", "cumesh"), ("meshoptimizer", "meshopt")],
                                        value="auto", label="Final simplification")
                    with gr.Row():
                        tx_normal = gr.Checkbox(value=True, label="Bake normal map")
                        tx_hidden = gr.Checkbox(value=True, label="Drop hidden inner surface")
                    tx_alpha = gr.Checkbox(value=False, label="Remove transparent backdrops",
                                           info="Transparent texels become cut-outs (glTF alpha mask, cutoff 0.1) "
                                                "instead of black planes in viewers; may also remove very transparent "
                                                "glass. The default follows the shape's model.")
                    tex_opts = OptionPanel("texture", tex_specs, way_of(texturers(None)[first], False).key)
                    tx_reset = recommended_note(" Transparent backdrops follow the mesh, and so do the steps when its "
                                                "saved state is continued.")
                    with gr.Accordion("Advanced", open=False):
                        tx_again = gr.Checkbox(value=False, interactive=False, label="Encode the mesh again",
                                               info="Instead of continuing from its saved state. Only for a mesh "
                                                    "that the chosen model can texture in both ways")
                        tx_export = gr.Radio([("GPU (faster)", "gpu"), ("CPU (previous behavior)", "cpu")],
                                             value="gpu", label="Export: closest-point queries and texture fill",
                                             info="Same surface; CPU = libigl + cv2 inpainting")
                    with gr.Accordion("Photo reprojection (experimental, off by default)", open=False):
                        tx_reproj = gr.Checkbox(value=False, label="Project the photo onto the front",
                                                info="Sharper front detail where the shape matches the photo; the "
                                                     "photo's lighting goes into the texture. Skipped when the camera "
                                                     "fit is unsure.",
                                                interactive="reproject" in post_specs)
                        tx_lm = gr.Checkbox(value=False, label="Align faces with landmarks (MediaPipe, Apache-2.0)",
                                            interactive=landmarks_ready,
                                            info=None if landmarks_ready else
                                            "Not installed: run tools/setup_landmarks.sh")
                    tx_run = gr.Button("Texture and export", variant="primary")
                with gr.Column(scale=2):
                    tx_view = gr.Model3D(label="Output: textured model", height=520, display_mode="solid",
                                         clear_color=(0.92, 0.92, 0.92, 1.0))
                    tx_info = gr.Markdown(elem_classes="stats")
                    tx_file = gr.File(label="Download GLB", interactive=False)
                    tx_gallery = results("Results of this job")
                    tx_stats = details()

    # "multiple": with the default ("once") a run of a new job would be dropped while the old job's is still going
    gpu = dict(concurrency_id="gpu", concurrency_limit=1, trigger_mode="multiple")
    quiet = dict(show_progress="hidden")
    of_background = [bg_shown, bg_view, bg_info, bg_stats, bg_use]
    of_shape = [sh_shown, sh_view, sh_info, sh_stats, sh_use]
    of_texture = [tx_shown, tx_view, tx_file, tx_info, tx_stats]
    to_shape = [bg_used, bg_gallery, bg_items, sh_input, sh_from, bg_card]
    way = [tx_key, tx_way, tx_again, tex_opts.sheet]
    to_texture = [sh_used, sh_gallery, sh_items, tx_input, tx_from, tx_alpha, sh_card, tx_model, tx_note] + way
    textures = [tx_gallery, tx_items, tx_card]
    tab = [job_path, job_name, new, image, bg_run, sh_run, tx_run] + of_background + to_shape + of_shape + to_texture \
        + of_texture + textures
    values = [tx_steps, tx_size, tx_faces, tx_simpl, tx_normal, tx_hidden, tx_alpha] + tex_opts.widgets + [tx_applied]

    def follow(event):
        """After an event that may change the texturer or the mesh: the recommended values, if it did."""
        event.success(recommend_texture, [sh_used, tx_key, tx_applied], values, api_name=False, **quiet)

    follow(new.click(new_job, None, tab))
    follow(gr.on([image.input, image.clear], detach_job, [job_path], tab, queue=False))

    # a result of Generate made again also brings its cut-out
    rebuilt = [job_path, sh_seed] + of_background + to_shape + of_shape + to_texture

    def open_phase(phase):
        """Browser side: a click on that phase's card."""
        return f"""() => document.querySelector('#phases input[value="{phase}"]').click()"""

    # a choice made while the one before is being answered counts; the clicks on the catalogues and the buttons that use
    # what they show are answered in the order they arrive
    each = dict(trigger_mode="multiple")
    turn = dict(concurrency_id="catalogues", concurrency_limit=1)
    bg_gallery.select(pick(view_background), [bg_items], [job_path] + of_background, api_name=False, **each, **turn,
                      **quiet)
    sh_gallery.select(pick(view_shape), [sh_items], [job_path] + of_shape, api_name=False, **each, **turn, **quiet)
    tx_gallery.select(pick(view_texture), [tx_items], [job_path] + of_texture, api_name=False, **each, **turn, **quiet)
    bg_use.click(use_background, [job_path, bg_shown], to_shape, **turn, **quiet) \
        .success(None, None, None, js=open_phase("shape"), api_name=False)
    used = sh_use.click(use_shape, [job_path, sh_shown], to_texture, **turn, **quiet)
    follow(used)
    used.success(None, None, None, js=open_phase("texture"), api_name=False)

    # click -> check of the models (the download window, if needed) -> start_* -> run_* -> finish_* (downloads_ui.py)
    def chain(button, start, start_io, run, run_io, view, finish, finish_io, after=None):
        def events(event, **names):
            started = event.success(start, *start_io, trigger_mode="multiple", **names, **quiet)
            started.failure(enable, None, [button], api_name=False, **quiet)
            done = started.success(run, *run_io, show_progress_on=[view], **names, **gpu)
            finished = done.success(finish, *finish_io, **names, **quiet)
            if after:
                after(finished)
            done.then(enable, None, [button], api_name=False, **quiet)
            if names:                          # after a download: the texturers' labels too (they depend on the mesh)
                event.success(texturer_labels, [sh_used], [tx_model], api_name=False, **quiet)
        return events

    window.guard(bg_run, need_background, [job_path, image, bg_model], chain(
        bg_run, start_background, ([job_path, image], [bg_req, job_path, job_name, new, bg_run]),
        run_background, ([bg_req, bg_model], [bg_result]), bg_view,
        finish_background, ([job_path, bg_result], [job_path] + of_background + to_shape)), shown)

    sh_model.change(shape_changed, [sh_model, sh_applied],
                    [bg_model, shape_opts.sheet, sh_steps] + shape_opts.widgets + [sh_applied], **quiet)
    sh_again.click(recommend_shape, [sh_model], [sh_steps] + shape_opts.widgets, api_name=False, **quiet)
    window.guard(sh_run, need_shape, [job_path, bg_used, sh_model], chain(
        sh_run, start_shape, ([job_path, bg_used], [sh_req, sh_run]),
        run_shape, ([sh_req, sh_model, sh_seed, sh_random, sh_steps] + shape_opts.widgets, [sh_result]), sh_view,
        finish_shape, ([job_path, sh_result], rebuilt), follow), shown)
    start = sh_upload.upload(start_upload, [job_path, image, sh_upload], [up_req, job_path, job_name, new], **quiet)
    run = start.success(upload_mesh, [up_req, sh_upload], [sh_result], show_progress_on=[tx_input], **gpu)
    follow(run.success(finish_shape, [job_path, sh_result], rebuilt,
                       api_name="finish_upload", **quiet))

    # "input": the user's choices, not those of offer_texturers. A dropdown also sends it when it loses the focus with
    # nothing changed, so the choice of tx_again is kept
    follow(tx_model.input(choose_texturer, [sh_used, tx_model, tx_again], way, api_name=False, **each, **quiet))
    follow(tx_again.input(choose_texturer, [sh_used, tx_model, tx_again], way, api_name=False, **each, **quiet))
    tx_reset.click(lambda folder, key: recommend_texture(folder, key, None), [sh_used, tx_key], values, api_name=False,
                   **quiet)
    window.guard(tx_run, need_texture, [job_path, sh_used, tx_key] + tex_opts.widgets, chain(
        tx_run, start_texture, ([job_path, sh_used], [tx_req, tx_run]),
        run_texture, ([tx_req, tx_key, tx_seed, tx_steps, tx_size, tx_faces, tx_simpl, tx_normal, tx_hidden, tx_alpha,
                       tx_reproj, tx_lm] + tex_opts.widgets + [tx_export], [tx_result]), tx_view,
        finish_texture, ([job_path, tx_result], [job_path] + of_texture + textures)), shown)

    def opened(event):
        """The menus were made when the server started: on `event` (the tab is opened) they are as the disk is now."""
        event(texturer_labels, [sh_used], [tx_model], api_name=False, **quiet)
        refresh(event, shown)

    restored = list(dict.fromkeys(
        tab + [bg_model, sh_model, sh_applied, sh_seed, sh_random, sh_steps, shape_opts.sheet, tx_model, tx_seed,
               tx_reproj, tx_lm, tx_export, landing] + shape_opts.widgets + way + values))

    def open_from(event, folder):
        """On `event`, with the tab open: the result (or the job of Generate) in the State `folder`, in its phase."""
        event(open_result, [folder], restored, api_name=False, concurrency_id="history", concurrency_limit=1) \
            .success(None, [landing], None, api_name=False,
                     js="""k => { document.querySelector(`#phases input[value="${k}"]`).click(); }""")
    return SimpleNamespace(opened=opened, project=project, open_result=open_from)
