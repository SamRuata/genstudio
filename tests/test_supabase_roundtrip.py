"""Required: a Supabase round trip, retrieved by sample_id and verified.

Everything else stubs the database, which is right for testing logic and
useless for testing that the schema matches what the service writes. The
bugs this catches are the ones a stub accepts happily: a column too
narrow, a CHECK constraint, a foreign key, a jsonb round trip that
reorders keys and breaks a signature.

That last one is the real prize. The signature is computed over
canonicalised JSON; Postgres stores jsonb with its own key ordering and
hands it back in that order. If canonicalisation were not
order-independent, every stored manifest would fail verification after a
round trip -- and the failure would look exactly like tampering.
"""
from __future__ import annotations

import hashlib
import time

import pytest

from src.provenance import build_manifest, sign_manifest, verify_manifest
from tests.conftest import requires_supabase

pytestmark = requires_supabase

MARKER = "pytest-roundtrip"


@pytest.fixture
def cleanup(live_client):
    yield
    rows = (live_client.table("samples").select("id")
            .eq("environment", MARKER).execute()).data or []
    for r in rows:
        live_client.table("provenance_manifests").delete().eq(
            "sample_id", r["id"]).execute()
    live_client.table("samples").delete().eq(
        "environment", MARKER).execute()


@pytest.fixture
def run_id(live_client) -> int:
    res = (live_client.table("runs").select("id")
           .eq("model_family", "ddpm")
           .order("created_at", desc=True).limit(1).execute())
    assert res.data, "no ddpm run -- train the model first"
    return int(res.data[0]["id"])


def test_sample_and_manifest_round_trip(live_client, run_id, cleanup):
    """Write a sample and its signed manifest, fetch by sample_id, verify."""
    png = f"pretend png bytes {time.time()}".encode()
    digest = hashlib.sha256(png).hexdigest()

    sample = live_client.table("samples").insert({
        "run_id": run_id, "sample_hash": digest, "generation_seed": 1234,
        "denoising_steps": 50, "latent_summary": None,
        "thumbnail_b64": "aGVsbG8=", "width": 28, "height": 28,
        "latency_ms": 144.12, "environment": MARKER,
    }).execute()
    sample_id = int(sample.data[0]["id"])

    manifest = build_manifest(sample_hash=digest, model_family="ddpm",
                              run_id=run_id, seed=1234,
                              parameters={"denoising_steps": 50,
                                          "sampler": "ddim", "eta": 0.0},
                              training={"dataset": "mnist"})
    signed, signature, _pub = sign_manifest(manifest)

    live_client.table("provenance_manifests").insert({
        "sample_id": sample_id, "signed_manifest_json": signed,
        "signature": signature, "signature_alg": signed["signature_alg"],
        "public_key_id": signed["public_key_id"],
    }).execute()

    # Retrieved by sample_id, exactly as /provenance/{id} does it.
    back = (live_client.table("provenance_manifests")
            .select("*, samples(id,sample_hash,generation_seed,"
                    "denoising_steps)")
            .eq("sample_id", sample_id).single().execute()).data

    assert back["signature"] == signature
    assert back["signature_alg"] == "Ed25519"

    # The signature survives the jsonb round trip.
    assert verify_manifest(back["signed_manifest_json"],
                           back["signature"]) is True

    # And the manifest still commits to the sample it is attached to.
    joined = back["samples"]
    if isinstance(joined, list):
        joined = joined[0]
    assert joined["sample_hash"] == digest
    assert (back["signed_manifest_json"]["content_binding"]["value"]
            == joined["sample_hash"])


def test_a_tampered_stored_manifest_fails_verification(live_client, run_id,
                                                       cleanup):
    """Round-tripping must not launder an edit.

    Writing an altered manifest to the database and reading it back gives
    a well-formed row whose signature no longer matches. That is the
    whole value of the signature: storage cannot make a lie true.
    """
    digest = hashlib.sha256(b"x").hexdigest()
    sample = live_client.table("samples").insert({
        "run_id": run_id, "sample_hash": digest, "generation_seed": 1,
        "thumbnail_b64": "aGVsbG8=", "environment": MARKER,
    }).execute()
    sample_id = int(sample.data[0]["id"])

    manifest = build_manifest(sample_hash=digest, model_family="ddpm",
                              run_id=run_id, seed=1, parameters={},
                              training={})
    signed, signature, _ = sign_manifest(manifest)
    signed["assertions"][1]["data"]["seed"] = 999        # the lie

    live_client.table("provenance_manifests").insert({
        "sample_id": sample_id, "signed_manifest_json": signed,
        "signature": signature, "signature_alg": "Ed25519",
        "public_key_id": signed["public_key_id"],
    }).execute()

    back = (live_client.table("provenance_manifests")
            .select("*").eq("sample_id", sample_id).single().execute()).data
    assert verify_manifest(back["signed_manifest_json"],
                           back["signature"]) is False


def test_thumbnail_cap_is_enforced_by_the_database(live_client, run_id,
                                                   cleanup):
    """The 4 KB limit is a CHECK constraint, not a convention.

    A policy enforced only in application code is a policy one refactor
    away from being gone.
    """
    from postgrest.exceptions import APIError

    with pytest.raises(APIError):
        live_client.table("samples").insert({
            "run_id": run_id,
            "sample_hash": hashlib.sha256(b"big").hexdigest(),
            "generation_seed": 1, "thumbnail_b64": "A" * 5000,
            "environment": MARKER,
        }).execute()


def test_runs_hold_the_evaluation(live_client):
    """Both models exist and both have been scored."""
    rows = (live_client.table("runs")
            .select("model_family,fid,inception_score,n_params").execute()
            ).data or []
    families = {r["model_family"] for r in rows}
    assert {"vae", "ddpm"} <= families
    assert all(r["fid"] is not None for r in rows
               if r["model_family"] in ("vae", "ddpm"))