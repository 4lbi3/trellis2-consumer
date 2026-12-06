"""History tab of the web UI: every result on disk, newest first. Three lists (textured models, shapes, cut-outs) over
the jobs of the Staged tab, those of Generate and every other GLB of the gallery folders. A result of a staged job opens
in the Staged tab, in its phase, with the results of the phases before it and the settings it was made with.
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import gradio as gr

from stages.artifacts import read_meta, shape_preview, thumbnail
from staged_ui import caption, clicked, generated, headline, post_note, ref

KINDS = (("Textured models", "texture"), ("Shapes", "shape"), ("Cut-outs", "background"))
CSS = """
.history-image, .history-mesh { display: none !important; }
#history:has(#history-kind input[value="background"]:checked) .history-image,
#history:not(:has(#history-kind input[value="background"]:checked)) .history-mesh { display: flex !important; }
/* a new list keeps the frame at the old place in the page (Gradio does not send "nothing chosen"): only with details */
#history:not(:has(.prose.stats p)) .catalogue button.thumbnail-item.selected {
    border-color: var(--border-color-primary); }
#history .catalogue .gallery-container, #history .catalogue .grid-wrap { max-height: 980px; }
"""


def find_report(glb):
    for cand in (glb.with_suffix(".json"), glb.parent / "report.json"):
        if cand.exists():
            try:
                report = json.loads(cand.read_text())
                if isinstance(report, dict):
                    return report
            except Exception:
                pass
    return None


def when(path):
    return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%d %b %H:%M").lstrip("0")


class Library:
    """What is on disk. `roots`: folders of jobs (Staged, Generate); `dirs`: folders searched for any GLB."""

    def __init__(self, roots, dirs, thumbs):
        self.roots = [Path(r).resolve() for r in roots]
        self.dirs, self.thumbs = [Path(d) for d in dirs], Path(thumbs)

    def jobs(self):
        return [job for root in self.roots if root.is_dir() for job in root.iterdir() if (job / "input.png").exists()]

    def artifact(self, path):
        """The stage result folder `path` is in (<job>/<stage>/<name>/...), or None."""
        for folder in Path(path).resolve().parents:
            if len(folder.parents) > 2 and folder.parents[2] in self.roots:
                return folder if (folder / "meta.json").exists() else None
        return None

    def glb_thumbnail(self, glb):
        own = glb.parent / "thumbnail.png"
        if glb.name == "model.glb" and own.exists():
            return own
        key = hashlib.sha1(f"{glb.resolve()}:{glb.stat().st_mtime_ns}".encode()).hexdigest()[:20]
        cached = self.thumbs / f"{key}.png"
        if not cached.exists():
            from preview_glb import thumbnail as render
            self.thumbs.mkdir(parents=True, exist_ok=True)
            render(glb, cached)
        return cached

    def find(self, kind):
        """The files of a kind, newest first: [(file, its stage result folder or None), ...]."""
        if kind == "texture":                 # staged shapes are GLBs too: they have their own list
            files = {p.resolve() for d in self.dirs + self.roots for p in d.rglob("*.glb")
                     if p.parent.parent.name != "shape"}
        elif kind == "shape":
            files = {p for job in self.jobs() for p in job.glob("shape/*/preview.glb")}
        else:
            files = {p for job in self.jobs() for p in [*job.glob("background/*/rgba.png"), job / "processed.png"]
                     if p.exists()}
        return [(p, self.artifact(p)) for p in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)]

    def item(self, kind, path, folder):
        """(picture, caption) of a file in the gallery. Every caption ends with the file's `ref`: no two are alike."""
        picture, text = self._item(kind, path, folder)
        return picture, f"{text} · {ref(path)}"

    def _item(self, kind, path, folder):
        if folder is not None and path.parent == folder:
            return str(thumbnail(folder) or path), f"{caption(folder)} · {when(path)}"
        if folder is not None:                # a step after the texture: what it did
            return str(self.glb_thumbnail(path)), f"{caption(folder)} · {post_note(read_meta(path.parent))} · " \
                                                  f"{when(path)}"
        if kind == "background":
            return str(path), f"Generate · {when(path)}"
        params = (find_report(path) or {}).get("params") or {}
        made = f"TRELLIS.2 {params['pipeline']} · seed {params.get('seed', '?')}" if params.get("pipeline") else \
            path.parent.name if path.name == "model.glb" else path.stem
        return str(self.glb_thumbnail(path)), f"{made} · {when(path)}"

    def opens(self, path, folder):
        """What the Staged tab opens for a result: the file itself when it is in a stage result's folder (the Staged
        tab shows that very file: a texture's original or a post-processed version), the job of a TRELLIS.2 run of
        Generate, or None."""
        if folder is not None:
            return Path(path)
        job = Path(path).resolve().parent
        return job if job.parent in self.roots and generated(job) else None

    def input_of(self, path, folder):
        """The photo a result comes from, when it is known."""
        for job in ([folder.parents[1]] if folder is not None else []) + [Path(path).parent]:
            if (job / "input.png").exists():
                return str(job / "input.png")
        return None


def build_history_tab(library, staged, summary):
    """`staged`: what build_staged_tab returned. `summary(report)`: a Generate report as Markdown. Returns the function
    that fills the tab on an event."""
    def scan(kind, shown, progress=gr.Progress()):
        """The list of `kind` and its rows (a click is answered from them, not from what the page has chosen since), and
        the result `shown` if it is still there, else nothing in the details."""
        items, rows = [], []
        for path, folder in progress.tqdm(library.find(kind), desc="Thumbnails"):
            try:
                items.append(library.item(kind, path, folder))
                rows.append([str(path), str(folder) if folder is not None else None, items[-1][1]])
            except Exception as e:
                print(f"history: {path}: {type(e).__name__}: {e}")
        place = next((i for i, row in enumerate(rows) if row[0] == shown), None)
        return (gr.update(value=items, selected_index=place), {"kind": kind, "rows": rows}, f"{len(rows)} results.",
                *(clear() if place is None else [gr.skip()] * len(details)))

    def select(listed, event: gr.SelectData):
        kind, rows = listed["kind"], listed["rows"]
        i = clicked(event, [row[2] for row in rows])
        if i is None:                          # of a list that is no longer there
            return [gr.skip()] * len(details)
        path, folder, _ = rows[i]
        path, folder = Path(path), Path(folder) if folder else None
        text = headline(read_meta(folder)) if folder is not None else ""
        if folder is not None and kind == "texture" and path.parent != folder:      # a post-processed version
            text += "\n\n" + post_note(read_meta(path.parent), bold=True)
        if folder is None and kind == "texture":
            report = find_report(path)
            text = summary(report) if report else ""
        file = folder / "mesh.glb" if kind == "shape" else path
        target = library.opens(path, folder)
        if folder is None and target is not None:
            text += "\n\nOpens in the Staged tab with these settings; its shape is made again there, from the photo."
        text += f"\n\n`{file}` · {file.stat().st_size / 2**20:.1f} MiB"
        mesh = None if kind == "background" else shape_preview(folder) if kind == "shape" else str(path)
        return (str(path) if kind == "background" else None, mesh, str(file), text, library.input_of(path, folder),
                gr.update(interactive=target is not None), str(target) if target is not None else None, str(path))

    def clear():
        return None, None, None, "", None, gr.update(interactive=False), None, None

    with gr.Column(elem_id="history"):
        listed, chosen, shown = gr.State({"kind": "texture", "rows": []}), gr.State(None), gr.State(None)
        with gr.Row(equal_height=False):
            kind = gr.Radio(list(KINDS), value="texture", show_label=False, container=False, elem_id="history-kind")
            count = gr.Markdown()
            again = gr.Button("Refresh", scale=0)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                gallery = gr.Gallery(label="Newest first", columns=4, fit_columns=False, height="auto",
                                     object_fit="contain", allow_preview=False, interactive=False, buttons=[],
                                     elem_classes="catalogue")
            with gr.Column(scale=1):
                with gr.Column(elem_classes="history-image"):
                    h_image = gr.Image(label="Cut-out", height=460, interactive=False)
                with gr.Column(elem_classes="history-mesh"):
                    h_mesh = gr.Model3D(label="Model", height=460, display_mode="solid",
                                        clear_color=(0.45, 0.45, 0.47, 1.0))
                go = gr.Button("Open in the Staged tab", variant="primary", interactive=False)
                h_info = gr.Markdown(elem_classes="stats")
                h_file = gr.File(label="Download", interactive=False)
                h_input = gr.Image(label="Made from", height=200, interactive=False, buttons=[])

    quiet = dict(api_name=False, show_progress="hidden")
    details = [h_image, h_mesh, h_file, h_info, h_input, go, chosen, shown]
    turn = dict(concurrency_id="history", concurrency_limit=1)        # answered in the order they arrive
    filled = dict(inputs=[kind, shown], outputs=[gallery, listed, count] + details, api_name=False, **turn)
    kind.change(clear, None, details, **turn, **quiet).then(scan, **filled)
    again.click(scan, **filled)
    # "multiple": with the default a click made while the one before is being answered is lost ("always_last" repeats
    # the data of the first), and the page would show and open another result than the one framed
    gallery.select(select, [listed], details, trigger_mode="multiple", **turn, **quiet)
    # the Staged tab is opened first, then filled: Gradio 6.15 misbehaves when a tab never opened gets updates
    # (an event without a function on the server starts no chain, hence the empty one)
    opened = go.click(lambda: None, None, None, js=click_tab("Staged"), **quiet)
    staged.open_result(opened.then, chosen)
    return lambda event: event(scan, **filled)


def click_tab(name):
    """Browser side: a click on one of the page's tabs."""
    return f"""() => [...document.querySelectorAll('button[role=tab]')]
                .find(b => b.innerText.trim() == "{name}").click()"""
