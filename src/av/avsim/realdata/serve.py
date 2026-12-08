"""Serve a local data folder to the viewer (stdlib only).

``serve(folder)`` starts a small HTTP server on ``127.0.0.1`` with the same
protection as :mod:`avsim.live`: a random token required on every request
(``X-AVSim-Token`` header or ``?token=``), Host/Origin/fetch-metadata checks,
and read-only access to the files listed in the manifest (no directory
traversal). It exposes:

* ``/`` - a viewer page that mounts ``AVSim.mount('#app', {dataset: {url, token}})``;
* ``/data/manifest.json`` - ``{"files": [...]}`` relative paths (what ``UrlSource`` reads);
* ``/data/<path>`` - the files themselves.

Nothing leaves the machine. This is a separate server rather than an extension
of :mod:`avsim.live` so the live loop stays unchanged.
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .discover import list_files

__all__ = ["serve", "DataServer"]

_EXT = (".bin", ".txt", ".json", ".jpg", ".jpeg", ".png", ".webp")
_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; "
        "connect-src 'self'; font-src 'self' data:; worker-src blob:; base-uri 'none'; form-action 'none'")


class DataServer:
    """Running server; see :func:`serve`.

    Attributes:
        url: Address to open (contains the token).
        data_url: Base URL for ``UrlSource`` (``.../data/``).
        token: Access token.
        port: TCP port.
    """

    def __init__(self, folder: str, port: int = 0, title: str = "av-sim data"):
        self.root = os.path.realpath(folder)
        self.files = [f for f in list_files(self.root) if f.lower().endswith(_EXT)]
        self.allowed = set(self.files)
        self.token = secrets.token_urlsafe(24)
        self.title = title
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), _handler(self))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True, name="avsim-data-http")
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?token={self.token}"

    @property
    def data_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/data/"

    def manifest(self) -> dict:
        return {"version": 1, "files": self.files}

    def page(self) -> bytes:
        try:
            from ..show import _bundle
            bundle = _bundle()
        except Exception:  # noqa: BLE001 - viewer bundle not built
            bundle = "document.body.textContent='av-sim bundle not found: run npm run build';"
        boot = ("(function(){var q=new URLSearchParams(location.search);"
                "window.sim=AVSim.mount('#app',{theme:q.get('theme')||'dark',lang:q.get('lang')||'en',dataset:{url:location.origin+'/data/',token:q.get('token')||'',sequence:q.get('seq')||undefined}});})();")
        html = ("<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
                "<meta name=\"referrer\" content=\"no-referrer\"><link rel=\"icon\" href=\"data:,\"><title>%s</title>"
                "<style>html,body{margin:0;height:100%%;background:#04060c;overflow:hidden}#app{position:fixed;inset:0}</style></head>"
                "<body><div id=\"app\"></div><script>%s</script><script>%s</script></body></html>") % (self.title, bundle, boot)
        return html.encode("utf-8")

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _repr_html_(self):
        return f'<a href="{self.url}" target="_blank" rel="noopener">Open av-sim data viewer</a>'

    def __repr__(self):
        return f"DataServer({len(self.files)} files at {self.url})"


def _handler(srv: DataServer):
    class H(BaseHTTPRequestHandler):
        server_version = "avsim-data"
        sys_version = ""

        def log_message(self, *a):
            pass

        def _send(self, status, body: bytes, ctype="application/json; charset=utf-8", extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _deny(self, status, why):
            self._send(status, json.dumps({"ok": False, "error": why}).encode())

        def _guard(self) -> bool:
            hosts = {f"127.0.0.1:{srv.port}", f"localhost:{srv.port}"}
            if (self.headers.get("Host") or "").lower() not in hosts:
                self._deny(403, "host")
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin not in {f"http://{h}" for h in hosts}:
                self._deny(403, "origin")
                return False
            site = self.headers.get("Sec-Fetch-Site")
            if site is not None and site not in ("same-origin", "none"):
                self._deny(403, "cross-site")
                return False
            tok = self.headers.get("X-AVSim-Token") or parse_qs(urlparse(self.path).query).get("token", [""])[0]
            if not hmac.compare_digest(tok.encode("utf-8"), srv.token.encode("utf-8")):
                self._deny(403, "token")
                return False
            return True

        def do_GET(self):  # noqa: N802
            path = urlparse(self.path).path
            if not self._guard():
                return
            if path in ("/", "/index.html"):
                return self._send(200, srv.page(), "text/html; charset=utf-8", {"Content-Security-Policy": _CSP})
            if path == "/data/manifest.json":
                return self._send(200, json.dumps(srv.manifest()).encode("utf-8"))
            if path.startswith("/data/"):
                rel = unquote(path[len("/data/"):])
                if rel not in srv.allowed:
                    return self._deny(404, "not found")
                full = os.path.realpath(os.path.join(srv.root, *rel.split("/")))
                if not full.startswith(srv.root + os.sep):
                    return self._deny(404, "not found")
                with open(full, "rb") as f:
                    body = f.read()
                ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
                return self._send(200, body, ctype)
            return self._deny(404, "not found")

    return H


def serve(folder: str, port: int = 0, open_browser: bool = False) -> DataServer:
    """Serve ``folder`` (a sequence or a parent of several) on 127.0.0.1 with a token.

    Example::

        srv = serve("/path/to/my/sequences")
        print(srv.url)        # open in a browser; the viewer reads srv.data_url with srv.token
        srv.stop()
    """
    srv = DataServer(folder, port=port)
    if open_browser:
        import webbrowser
        webbrowser.open(srv.url)
    return srv
