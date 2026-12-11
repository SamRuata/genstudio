"""Shared fixtures.

These tests load the REAL checkpoints. That is affordable here in a way
it was not in earlier products: both models together are about 6 MB, and
a 4-step DDPM sample takes a fraction of a second. Testing the real
models matters because two of the required tests -- output shape and
sampling determinism -- are claims about the models themselves, and a
stub would make them vacuous.

What IS stubbed is Supabase. The database is where the tests would
otherwise become slow, flaky, and dependent on credentials that CI does
not have. The one test that genuinely needs a live database lives in
test_supabase_roundtrip.py and skips without one.

An ephemeral signing key is generated when the environment has none, so
the manifest tests run in CI with no secrets at all. That is deliberate:
a test suite that cannot run without production credentials is a test
suite that stops being run.
"""
from __future__ import annotations

import base64
import os
from typing import Dict, List, Optional

import pytest


def _ensure_signing_key() -> None:
    """A throwaway Ed25519 key for CI.

    Runs at import, before any test module imports api.main, and never
    overwrites a real key from .env.
    """
    if os.environ.get("SIGNING_PRIVATE_KEY"):
        return
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    raw = ed25519.Ed25519PrivateKey.generate().private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption())
    os.environ["SIGNING_PRIVATE_KEY"] = base64.b64encode(raw).decode()
    os.environ.setdefault("SIGNING_KEY_ID", "test-ed25519")


_ensure_signing_key()
os.environ.setdefault("ENVIRONMENT", "test")


def has_supabase_creds() -> bool:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    return bool(os.environ.get("SUPABASE_URL")
                and os.environ.get("SUPABASE_SERVICE_KEY"))


requires_supabase = pytest.mark.skipif(
    not has_supabase_creds(),
    reason="SUPABASE_URL / SUPABASE_SERVICE_KEY not set")


class RecordingTable:
    """Accepts inserts, hands back incrementing ids, remembers everything."""

    def __init__(self, name: str, store: Dict) -> None:
        self.name = name
        self.store = store
        self._rows: List[Dict] = []

    def insert(self, rows):
        rows = rows if isinstance(rows, list) else [rows]
        out = []
        for r in rows:
            self.store["next_id"] += 1
            rec = dict(r, id=self.store["next_id"])
            self.store.setdefault(self.name, []).append(rec)
            out.append(rec)
        self._rows = out
        return self

    def select(self, *_a, **_k):
        self._rows = self.store.get(self.name, [])
        return self

    def eq(self, *_a, **_k):
        return self

    def order(self, *_a, **_k):
        return self

    def limit(self, *_a, **_k):
        return self

    def execute(self):
        return type("Res", (), {"data": list(self._rows)})()


class RecordingClient:
    def __init__(self) -> None:
        self.store: Dict = {"next_id": 0,
                            "runs": [{"id": 1, "model_family": "vae",
                                      "name": "vae_test", "epochs": 20,
                                      "n_params": 220385},
                                     {"id": 2, "model_family": "ddpm",
                                      "name": "ddpm_test", "epochs": 20,
                                      "n_params": 1304257}]}
        self.store["next_id"] = 100

    def table(self, name: str):
        return RecordingTable(name, self.store)


@pytest.fixture
def api(monkeypatch):
    """TestClient with real models and a recorded database."""
    from fastapi.testclient import TestClient

    import api.main as m

    client = RecordingClient()
    monkeypatch.setattr(m, "supabase", lambda: client)
    monkeypatch.setattr(m, "_run_ids", {"vae": 1, "ddpm": 2})
    m.METRICS.update({"requests": 0, "samples_generated": 0,
                      "manifests_signed": 0, "errors": 0,
                      "log_failures": 0})

    yield TestClient(m.app), m, client


@pytest.fixture
def live_client():
    if not has_supabase_creds():
        pytest.skip("no Supabase credentials")
    from supabase import create_client

    return create_client(os.environ["SUPABASE_URL"],
                         os.environ["SUPABASE_SERVICE_KEY"])