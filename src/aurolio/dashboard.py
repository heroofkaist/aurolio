"""Read-only dashboard for verified benchmark bundles and local SDK telemetry."""

import json
import sqlite3
from collections.abc import Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

from tokenpilot.evidence import verify_evidence_bundle

from .storage import read_activity

ENGINES = (
    ("context", "Context", "Remove repeated unpinned context blocks."),
    ("cache", "Cache", "Attach a stable key for an explicitly reusable context prefix."),
    ("tools", "Tools", "Remove identical tool definitions from the adapter input."),
    ("navigation", "Navigation", "Pass a bounded, caller-provided navigation hint."),
    ("experience", "Verified experience", "Reuse a short approved note in the same scope."),
    ("environment", "Environment", "Pass a bounded hint for the adapter's execution environment."),
    ("model", "Model routing", "Choose an approved model when paired results support it."),
)

_CONDITION_LABELS = {
    "baseline": "Baseline",
    "cheap_symbol_lookup": "Cheap symbol lookup",
    "adaptive_contextual_retrieval": "Adaptive contextual retrieval",
}


def _load_bundle(path: Path) -> dict | None:
    summary_path = path / "summary.json"
    if not summary_path.is_file() or summary_path.is_symlink():
        return None
    snapshot = summary_path.read_bytes()
    audit = verify_evidence_bundle(path)
    if not audit.valid or snapshot != summary_path.read_bytes():
        return None
    summary = json.loads(snapshot)
    conditions = summary["conditions"]
    arms = []
    for key in sorted(conditions, key=lambda key: (key != "baseline", key)):
        data = conditions[key]
        arms.append({
            "id": key,
            "label": _CONDITION_LABELS.get(key, key.replace("_", " ").capitalize()),
            "attempts": data["tasks_attempted"],
            "passes": data["tasks_passed"],
            "tokens": data["total_tokens"],
            "cost_usd": data["estimated_local_compute_usd"],
            "cost_per_success_usd": data.get(
                "fully_loaded_cost_per_successful_task_usd", data["cost_per_successful_task_usd"],
            ),
        })
    return {
        "id": audit.bundle_id,
        "label": (
            "Stage 10G · sealed readiness" if path.name == "stage10g_sealed_readiness"
            else path.name.replace("_", " ").capitalize()
        ),
        "origin": audit.summary["data_origin"],
        "model": audit.summary["model_id"],
        "mode": audit.summary["benchmark_mode"],
        "comparison_eligible": summary.get("comparison_eligible") is True,
        "arms": arms,
    }


def dashboard_data(bundle_paths: Iterable[Path], database: Path | None) -> dict:
    bundles = []
    seen = set()
    invalid = 0
    for path in bundle_paths:
        try:
            bundle = _load_bundle(path)
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            bundle = None
        if bundle is None:
            invalid += 1
        elif bundle["id"] not in seen:
            bundles.append(bundle)
            seen.add(bundle["id"])
    activity = []
    activity_error = False
    if database is not None and database.exists():
        try:
            activity = read_activity(database)
        except (OSError, sqlite3.Error):
            activity_error = True
    return {
        "bundles": bundles,
        "invalid_bundles": invalid,
        "activity": activity,
        "activity_error": activity_error,
        "engines": [
            {"id": code, "label": label, "description": description}
            for code, label, description in ENGINES
        ],
    }


_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def create_server(port: int, bundles: Iterable[Path], database: Path | None) -> ThreadingHTTPServer:
    """Bind a read-only HTTP server to the loopback interface."""
    bundle_paths = tuple(bundles)
    assets = files("aurolio").joinpath("static")
    verified = dashboard_data(bundle_paths, None)

    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            listening_port = self.server.server_port
            allowed_hosts = {f"127.0.0.1:{listening_port}", f"localhost:{listening_port}"}
            if self.headers.get("Host") not in allowed_hosts:
                self.send_error(403)
                return
            if self.path == "/api/dashboard":
                runtime = dashboard_data((), database)
                response = verified | {
                    "activity": runtime["activity"], "activity_error": runtime["activity_error"],
                }
                body = json.dumps(response, allow_nan=False).encode()
                mime = "application/json"
            elif self.path in _ASSETS:
                name, mime = _ASSETS[self.path]
                body = assets.joinpath(name).read_bytes()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; "
                "base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
