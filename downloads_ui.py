"""Model downloads in the web UI: every registered model is in the menus, marked when its weights are still to download
or when it cannot run here, and a click on a run button checks them first.

Nothing missing: the run starts. Something missing: a window lists it (download, disk, license) and, on the user's
click, downloads it with progress, stop and resume; then the run starts with the settings of the page, which the window
covers. What each model needs, the sizes and the download itself are in model_weights.py and ModelSpec.status().
"""
import html
import threading
import time

import gradio as gr

CSS = """
/* open, and downloading or asking, follow the content of `status`: no column, row or button is shown or hidden by an
   event. Gradio 6.15 shows a column's own progress over its buttons, breaks the page on an error and may miss a
   button's change */
.dl-window { display: none !important; }
.dl-window:has(.dl-open) { display: flex !important; }
.dl-box:has(.dl-running) .dl-ask, .dl-box:not(:has(.dl-running)) .dl-run { display: none !important; }
.dl-window { position: fixed; inset: 0; z-index: 1000; padding: 5vh 16px; overflow-y: auto; align-items: center;
             background: rgba(0, 0, 0, .65); }
.dl-box { width: 100%; max-width: 860px; margin: 0 auto; padding: 20px; border-radius: 8px; flex-grow: 0 !important;
          background: var(--background-fill-primary); border: 1px solid var(--border-color-primary); }
.dl-box progress { display: block; width: 100%; height: 14px; margin: 8px 0; accent-color: var(--color-accent); }
.dl-box td:last-child { white-space: normal; }
.dl-error { padding: 10px 12px; border-left: 4px solid #dc2626; background: rgba(220, 38, 38, .12); }
.dl-note { padding: 0 4px; font-size: var(--text-sm); overflow-wrap: anywhere; }
/* models that cannot run here: visible, not selectable (a click is refused on the server too) */
label[data-testid*="(not available here)"], li[role="option"][aria-label*="(not available here)"] {
    opacity: .45; pointer-events: none; }
"""
OPEN, RUNNING = '<i class="dl-open"></i>', '<i class="dl-running"></i>'     # read by the CSS above
UNAVAILABLE = " (not available here)"


def gb(n):
    return f"{n / 1e9:.1f} GB" if n >= 5e7 else f"{n / 1e6:.1f} MB" if n >= 1e5 else "< 0.1 MB"


def brief(why, limit=110):
    """(beginning of a reason, whole reason when there is more): the registry's may hold a long command."""
    if len(why) <= limit:
        return why, ""
    cut = max(why.rfind(mark, 0, limit) for mark in (", or ", "; ", ": "))
    return (why[:cut] if cut > 0 else why[:limit].rsplit(" ", 1)[0]) + "…", why


class Models:
    """The registry and model_weights.py as the UI sees them. `needs`: [(stage, key), ...] of one run."""

    def __init__(self, registry):
        self.registry = registry

    def _specs(self, needs):
        return [self.registry.get(stage, key) for stage, key in needs]

    def unavailable(self, needs):
        """Why these models cannot run on this machine ("" when they can, weights aside)."""
        for spec in self._specs(needs):
            if hasattr(spec, "status"):
                status = spec.status()
                why = status.reason if status.state == "unavailable" else ""
            else:                             # registry without download information: missing weights count too
                ok, reason = spec.check()
                why = "" if ok else reason
            if why:
                return why
        return ""

    def plan(self, needs, extra=None):
        """model_weights.Plan of what is still to download, or None when nothing is."""
        specs = self._specs(needs)
        if not all(hasattr(s, "status") for s in specs):
            return None
        from model_weights import plan
        from stages.registry import options_with_defaults
        options = {}                              # with the defaults: they decide which weights a run reads
        for s in specs:                           # one call for the whole run, so that it names one pipeline
            options.setdefault(s.key, {}).update(options_with_defaults(s, (extra or {}).get(s.key) or {}))
        p = plan(specs, options)
        return p if p.missing else None

    def fetch(self, items, cancel):
        from model_weights import fetch
        return fetch(items, cancel)


class Download:
    """A download asked for by a page: in the queue, then started."""

    def __init__(self):
        self.cancel, self.started = threading.Event(), False


class Menu:
    """Choices of a model menu. `entries`: [(label, value, needs), ...]."""

    def __init__(self, models, entries):
        self.models, self.entries = models, entries

    def read(self):
        """(choices, reasons of those that cannot run here, value ready first) as the disk is now."""
        choices, notes, ready, runnable = [], [], None, None
        for label, value, needs in self.entries:
            why = self.models.unavailable(needs)
            plan = None if why else self.models.plan(needs)
            if why:
                short, whole = brief(why)
                notes.append(f"- **{label}**: {short}"
                             + (f"<details><summary>Details</summary>`{whole}`</details>" if whole else ""))
                label += UNAVAILABLE
            else:
                runnable = runnable if runnable is not None else value
                if plan:
                    label += f" · download {gb(plan.download_bytes)}"
                elif ready is None:
                    ready = value
            choices.append((label, value))
        return choices, "\n".join(["Not available here:"] + notes) if notes else "", \
            ready if ready is not None else runnable

    def update(self):
        return gr.update(choices=self.read()[0])


class DownloadWindow:
    """The window, shared by every run button of the page."""

    def __init__(self, models):
        self.models = models
        self.buttons = 0
        self.running = {}                     # session -> Download
        self.pending = gr.State(None)         # {"button": index, "needs": [...], "extra": {...}} of the last click
        self.ready = gr.State(False)          # whether the run of `pending` can start
        with gr.Column(elem_classes="dl-window"):
            with gr.Column(elem_classes="dl-box"):
                self.text = gr.Markdown(elem_classes="stats")
                self.status = gr.HTML()
                with gr.Row(elem_classes="dl-ask"):
                    self.cancel = gr.Button("Cancel")
                    self.download = gr.Button("Download and generate", variant="primary")
                with gr.Row(elem_classes="dl-run"):
                    self.stop = gr.Button("Stop")
        self.downloaded = self._wire()

    def guard(self, button, needs, inputs, run, menus=()):
        """Check the models when `button` is clicked, then run. `needs(*inputs)` -> (needs, {key: options} or None); it
        raises gr.Error for what would stop the run anyway (no image...). `run(event, **names)` adds the run's events
        after `event`; it is called twice: for a click with nothing missing, and after a download (without API
        names), which also refreshes `menus`: those of the same tab."""
        index, self.buttons = self.buttons, self.buttons + 1

        def check(*values):
            wanted, extra = needs(*values)
            why = self.models.unavailable(wanted)
            if why:
                raise gr.Error(f"This model cannot run here: {brief(why)[0]}")
            plan = self.models.plan(wanted, extra)
            panel = self.ask(plan) if plan else (gr.skip(),) * len(self.panel)
            return ({"button": index, "needs": wanted, "extra": extra}, plan is None) + panel

        def go(pending, ready):
            if not (ready and pending and pending["button"] == index):
                raise gr.Error(visible=False, print_exception=False)      # ends the chain here, silently
            return gr.update(interactive=False), False        # once: a download stopped in the queue ends here too

        quiet = dict(api_name=False, show_progress="hidden")
        checked = button.click(check, inputs, [self.pending, self.ready] + self.panel, **quiet)
        for event, names in ((checked, {}), (self.downloaded, {"api_name": False})):
            started = event.success(go, [self.pending, self.ready], [button, self.ready], **quiet)
            run(started, **names)
        refresh(started.success, menus)

    # ------------------------------------------------------------------ what the window shows

    @property
    def panel(self):
        return [self.text, self.status, self.download]

    def ask(self, plan, error="", label="Download and generate"):
        """The outputs `panel` with the list of what is missing and the question."""
        status = f'<div class="dl-error" role="alert">{html.escape(error)}</div>' if error else ""
        return describe(plan), OPEN + status, gr.update(interactive=plan.enough, value=label)

    def busy(self, status):
        return gr.skip(), OPEN + RUNNING + status, gr.skip()

    def close(self):
        return gr.skip(), "", gr.skip()

    def stopped(self, plan):
        if plan is None:                          # it had just ended, or another page has downloaded it
            return self.close()
        text, _, button = self.ask(plan, label="Resume download")
        return text, OPEN + "Stopped. What was downloaded is kept: it resumes from there.", button

    def _wire(self):
        """The window's own events; returns the one that ends a download."""
        def begin(request: gr.Request):
            self.running[request.session_hash] = Download()
            return self.busy(bar(None, "Waiting for the runs before this one…"))

        # Only fetch() draws the window while it runs: when a generator ends, Gradio sends its last output again, over
        # anything another event drew meanwhile.
        def fetch(pending, request: gr.Request):
            session = request.session_hash
            download = self.running.get(session)
            if download is None or not pending:   # stopped while it waited in the queue
                yield (gr.skip(),) * (len(self.panel) + 1)
                return
            download.started = True
            error = None
            try:
                plan = self.models.plan(pending["needs"], pending["extra"])
                shown = 0
                for p in (self.models.fetch(plan.missing, download.cancel) if plan else ()):
                    if time.monotonic() - shown > 0.4:
                        shown = time.monotonic()
                        yield self.busy(bar(p)) + (False,)
            except Exception as e:
                kind = getattr(e, "kind", None)
                error = "" if kind == "cancelled" else str(e) if kind else \
                    "The download failed (details in the console)."
                if kind == "gated":               # its message is the help already in the list
                    error = "Hugging Face refused the download: the access described above is missing."
                if not kind:
                    print(f"download failed: {type(e).__name__}: {e}")
            finally:                              # also when the page is closed: the files stay, the next one resumes
                download.cancel.set()
                if self.running.get(session) is download:
                    del self.running[session]
            left = self.models.plan(pending["needs"], pending["extra"])
            if left is None:
                yield self.close() + (True,)
            elif error == "":
                yield self.stopped(left) + (False,)
            else:
                yield self.ask(left, error or "Some files are still missing.", "Resume download") + (False,)

        def stop(pending, request: gr.Request):
            download = self.running.get(request.session_hash)
            if download is None or not pending:
                return (gr.skip(),) * len(self.panel)
            download.cancel.set()
            if download.started:                  # fetch() stops within a second and draws the window
                return (gr.skip(),) * len(self.panel)
            del self.running[request.session_hash]
            return self.stopped(self.models.plan(pending["needs"], pending["extra"]))

        # in the GPU queue: converting Pixal3D's weights needs memory that a run beside it could be using
        # "multiple": after Stop in the queue, Resume must not be dropped while the stopped one still waits there
        downloaded = self.download.click(begin, None, self.panel, api_name=False, show_progress="hidden") \
            .success(fetch, [self.pending], self.panel + [self.ready], api_name=False, show_progress="hidden",
                     concurrency_id="gpu", concurrency_limit=1, trigger_mode="multiple")
        self.stop.click(stop, [self.pending], self.panel, api_name=False, show_progress="hidden", queue=False)
        self.cancel.click(lambda: "", None, [self.status], api_name=False, show_progress="hidden", queue=False)
        return downloaded


def refresh(event, menus):
    """On `event`, the labels of `menus` [(component, Menu), ...] as the disk is now. Only for menus of the open tab."""
    if menus:
        event(lambda: [m.update() for _, m in menus] if len(menus) > 1 else menus[0][1].update(), None,
              [c for c, _ in menus], api_name=False, show_progress="hidden")


def describe(plan):
    """What is missing, as Markdown."""
    n = len(plan.missing)
    lines = ["### Download needed",
             f"{'One item is' if n == 1 else f'{n} items are'} not on this computer yet: "
             f"**{gb(plan.download_bytes)}** to download, once. Then the generation starts with the settings you "
             "chose.",
             "", "| Item | Download | On disk | Peak on disk | License |", "|---|---|---|---|---|"]
    lines += [f"| {i.name} | {gb(i.download_bytes)} | {gb(i.disk_bytes)} | {gb(i.peak_bytes)} | {i.license} |"
              for i in plan.missing]
    lines.append("")
    for path, required, free in plan.disks:
        lines.append(f"- Disk of `{path}`: {gb(required)} more needed at the peak, {gb(free)} free")
    if not plan.enough:
        lines += ["", "⚠ **Not enough free space.** Free some, then press the run button again."]
    for i in plan.gated:                          # whether this machine already has access, only the download finds out
        lines += ["", f"⚠ If you have not done this yet: {i.gate_help}"]
    lines += ["", "Other generations wait while it downloads. Closing the page stops it; it resumes next time."]
    return "\n".join(lines)


def bar(p, text=""):
    """Progress as HTML: GB and percent."""
    if p is None:
        return f"<div>{html.escape(text)}</div><progress></progress>"
    share = min(1.0, p.done_bytes / p.total_bytes) if p.total_bytes else 0.0
    phase = {"download": "Downloading", "convert": "Converting", "check": "Checking"}.get(p.phase, p.phase)
    value = "" if p.phase == "convert" else f' value="{share:.4f}"'
    return (f"<div><b>{share:.0%}</b> · {p.done_bytes / 1e9:.2f} of {p.total_bytes / 1e9:.2f} GB · {phase} "
            f"{html.escape(p.item)}{' · ' + html.escape(p.text) if p.text else ''}</div><progress{value}></progress>")
