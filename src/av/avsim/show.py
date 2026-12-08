"""Show a log in the av-sim viewer inside a notebook, or save it as one HTML file.

The viewer is the same WebGL player as the browser version. The bundle is embedded
inline, so it works offline in JupyterLab, VS Code, Colab-style frontends and in
``jupyter nbconvert --to html`` output. Each viewer lives in its own iframe with a
unique id, so several can appear in one notebook without clashing, and each one
releases its WebGL context when its output is removed.

Example:
    >>> from avsim.show import show
    >>> show("run.json", height=560)                          # doctest: +SKIP
    >>> show(student_log, compare=[reference_log], labels=["student", "reference"])  # doctest: +SKIP
"""
from __future__ import annotations

import functools
import gzip
import html as _html
import json
import math
import os
import uuid
from pathlib import Path

__all__ = ["show", "viewer_html", "Viewer", "embed_js_path"]

_ENV = "AVSIM_EMBED_JS"


def embed_js_path() -> Path:
    """Locate ``av-sim.embed.js``.

    The search order is the ``AVSIM_EMBED_JS`` environment variable, the package's
    ``_assets`` folder (student repositories ship it there), then ``dist/`` of the
    repository this file lives in, then ``./dist`` of the working directory.

    Returns:
        Path to the bundle.

    Raises:
        FileNotFoundError: if none of the places has the file. Run ``npm run build`` in the
            av-sim repository, or set ``AVSIM_EMBED_JS``.
    """
    here = Path(__file__).resolve().parent
    cands = [os.environ.get(_ENV), here / "_assets" / "av-sim.embed.js", here.parent.parent / "dist" / "av-sim.embed.js",
             Path.cwd() / "dist" / "av-sim.embed.js"]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError("av-sim.embed.js not found. Run `npm run build` in the av-sim repository, "
                            f"copy dist/av-sim.embed.js to {here / '_assets'}, or set {_ENV}.")


@functools.lru_cache(maxsize=1)
def _bundle_text(path: str, mtime: float) -> str:
    return Path(path).read_text(encoding="utf-8").replace("</script", "<\\/script")


def _bundle() -> str:
    p = embed_js_path()
    return _bundle_text(str(p), p.stat().st_mtime)


def _plain(obj):
    """Make an object JSON-safe: NumPy to Python, NaN/inf to ``None``."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if np is not None:
        if isinstance(obj, np.ndarray):
            return _plain(obj.tolist())
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            obj = float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _load(log) -> dict:
    """Accept a parsed log, a path to ``.json`` / ``.json.gz``, or a JSON string."""
    if isinstance(log, (str, os.PathLike)):
        s = os.fspath(log)
        if isinstance(log, str) and s.lstrip().startswith("{"):
            return json.loads(s)
        p = Path(s)
        if not p.is_file():
            raise FileNotFoundError(f"log file not found: {p}")
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    if isinstance(log, dict):
        return log
    raise TypeError("log must be a dict, a path to a log .json file, or a JSON string")


def _logs_json(log, compare) -> str:
    logs = [_load(log)] + [_load(c) for c in ([] if compare is None else (compare if isinstance(compare, (list, tuple)) else [compare]))]
    if len(logs) > 3:
        raise ValueError("the viewer compares up to 3 logs at once (one main log and two others)")
    return json.dumps(_plain(logs), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def _document(log, compare, labels, theme, camera, ui, chart, inspector, autoplay, uid, title) -> str:
    opts = {"theme": theme, "ui": ui, "autoplay": autoplay}
    if chart is not None:
        opts["chart"] = chart
    if camera:
        opts["camera"] = camera
    if inspector is not None:
        opts["inspector"] = inspector
    if labels:
        opts["labels"] = list(labels)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_html.escape(title)}</title>
<style>html,body{{margin:0;height:100%;background:#04060c;overflow:hidden}}#avsim-{uid}{{position:fixed;inset:0}}</style></head>
<body><div id="avsim-{uid}"></div>
<script>{_bundle()}</script>
<script type="application/json" id="avsim-data-{uid}">{_logs_json(log, compare)}</script>
<script>(function(){{
  var logs = JSON.parse(document.getElementById("avsim-data-{uid}").textContent);
  var opts = {json.dumps(opts)};
  opts.log = logs;
  var v = AVSim.mount(document.getElementById("avsim-{uid}"), opts);
  window.addEventListener("pagehide", function(){{ try {{ v.destroy(); }} catch (e) {{}} }});
}})();</script></body></html>"""


class Viewer:
    """A rendered viewer. Notebook frontends show it through ``_repr_html_``.

    Attributes:
        html: The iframe markup used in notebooks.
        document: The full standalone HTML page.
    """

    def __init__(self, document: str, height: int, uid: str):
        self.document = document
        self.height = height
        self.uid = uid
        srcdoc = _html.escape(document, quote=True)
        self.html = (f'<div class="avsim-nb" style="margin:4px 0"><iframe id="avsim-frame-{uid}" title="av-sim viewer" srcdoc="{srcdoc}" loading="lazy" allow="fullscreen" '
                     f'style="width:100%;height:{int(height)}px;border:0;border-radius:12px;background:#04060c;display:block"></iframe></div>')

    def _repr_html_(self) -> str:
        return self.html

    def save(self, path) -> str:
        """Write the standalone page to ``path`` and return the path."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.document, encoding="utf-8")
        return os.fspath(path)


def show(log_or_path, height: int = 600, compare=None, labels=None, theme: str = "dark", camera: str | None = None,
         ui: str = "full", chart: bool | None = None, inspector: bool | None = None, autoplay: bool = False, display: bool = False):
    """Show a log in the viewer inside a notebook cell.

    Put it last in a cell (or pass ``display=True``). Press the folder button to load another log,
    or drop a ``log.json`` on the viewer.

    Args:
        log_or_path: A parsed log (schema v1), a path to a ``.json`` / ``.json.gz`` file, or a JSON string.
        height: Height of the viewer in pixels.
        compare: One log (or a list of up to two) shown as coloured ghost cars next to the main one,
            with a metrics table and a time-series chart per log.
        labels: Names for the logs, main first (default: ``meta.label`` of each log).
        theme: ``"dark"`` or ``"light"``.
        camera: ``"top"``, ``"chase"`` or ``"cockpit"`` (default: the one that suits the scenario).
        ui: ``"full"`` or ``"compact"``.
        chart: Open the time-series chart panel (default: only when the viewer is at least 560 px high).
        inspector: Open the inspector panel (default: only when the viewer is wide).
        autoplay: Start playing (ignored when the browser asks for reduced motion).
        display: Also display it right away (needs IPython).

    Returns:
        ``IPython.display.HTML`` when IPython is installed, otherwise a :class:`Viewer`
        (both render in notebooks). The standalone page is ``viewer.document`` on the
        :class:`Viewer`; use :func:`viewer_html` to write it to a file.

    Raises:
        FileNotFoundError: if the log file or the viewer bundle is missing.
        TypeError: if ``log_or_path`` is not a dict, path or JSON string.
    """
    uid = uuid.uuid4().hex[:10]
    doc = _document(log_or_path, compare, labels, theme, camera, ui, chart, inspector, autoplay, uid, "av-sim viewer")
    v = Viewer(doc, height, uid)
    try:
        from IPython.display import HTML, display as _display
    except ImportError:
        return v
    out = HTML(v.html)
    out.viewer = v
    if display:
        _display(out)
    return out


def viewer_html(log, path, compare=None, labels=None, theme: str = "dark", camera: str | None = None, chart: bool | None = None) -> str:
    """Write one self-contained HTML page that plays a log (no network needed).

    Args:
        log: A parsed log, a path to a log file, or a JSON string.
        path: Output ``.html`` path.
        compare: Optional logs to overlay as ghosts (see :func:`show`).
        labels: Names for the logs, main first.
        theme: ``"dark"`` or ``"light"``.
        camera: Initial camera.
        chart: Open the chart panel (default: automatic).

    Returns:
        The output path as a string.
    """
    uid = uuid.uuid4().hex[:10]
    doc = _document(log, compare, labels, theme, camera, "full", chart, None, False, uid, "av-sim viewer")
    return Viewer(doc, 600, uid).save(path)
