"""Environment bootstrap helpers (e.g., SSL cert handling for requests)."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

PROJECT_CA_BUNDLE = Path(__file__).resolve().parent.parent / "certs/ca_bundle"
DEBUG_FLAG = os.getenv("LC_MINI_DEBUG_BOOTSTRAP") == "1"


def _log(message: str) -> None:
    if DEBUG_FLAG:
        print(f"[bootstrap] {message}")


def ensure_request_ca_bundle(explicit_path: Optional[str] = None) -> None:
    """Guarantee REQUESTS_CA_BUNDLE points to a readable CA file."""
    existing = os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("SSL_CERT_FILE")
    if existing:
        _log("Existing CA env var detected; skipping bootstrap.")
        _patch_certifi(existing)
        return

    if explicit_path:
        candidate = Path(explicit_path)
        if candidate.exists():
            os.environ["REQUESTS_CA_BUNDLE"] = str(candidate)
            return

    for candidate in (
        PROJECT_CA_BUNDLE,
        Path("/etc/ssl/cert.pem"),
        Path("/etc/ssl/certs/ca-certificates.crt"),
    ):
        if candidate.exists():
            _apply_bundle(candidate)
            return

    try:
        import certifi  # type: ignore
    except ImportError:
        return

    source = Path(certifi.where())
    if not source.exists():
        return

    cache_dir = Path(tempfile.gettempdir()) / "langchain-mini-project"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "cacert.pem"
    if not target.exists():
        shutil.copy(source, target)
        _log(f"Copied certifi bundle to {target}")
    else:
        _log(f"Reusing cached cert bundle at {target}")
    _apply_bundle(target)


def _apply_bundle(path: Path) -> None:
    path = path.resolve()
    os.environ["REQUESTS_CA_BUNDLE"] = str(path)
    _log(f"Set REQUESTS_CA_BUNDLE to {path}")
    _patch_certifi(str(path))


def _patch_certifi(bundle_path: str) -> None:
    """Monkey patch certifi.where so requests honors the accessible bundle."""
    try:
        import certifi  # type: ignore
    except Exception as exc:  # pragma: no cover - certifi missing only in edge cases
        _log(f"certifi import failed: {exc}")
        return

    try:
        def _local_where() -> str:
            return bundle_path

        certifi.where = _local_where  # type: ignore[attr-defined]
        _log(f"Patched certifi.where() to return {bundle_path}")
    except Exception as exc:  # pragma: no cover
        _log(f"Failed to patch certifi.where(): {exc}")

