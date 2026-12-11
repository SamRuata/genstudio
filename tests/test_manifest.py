"""The provenance manifest: schema, signature, and what breaks it."""
from __future__ import annotations

import base64
import copy
import hashlib

import pytest

from src.provenance import (build_manifest, canonical, sign_manifest,
                            verify_content, verify_manifest)

REQUIRED_TOP_LEVEL = {"claim_generator", "instance_id", "format",
                      "created_at", "content_binding", "assertions",
                      "signature_alg", "public_key_id", "public_key"}


@pytest.fixture
def signed():
    manifest = build_manifest(
        sample_hash="a" * 64, model_family="ddpm", run_id=2, seed=1234,
        parameters={"denoising_steps": 50, "sampler": "ddim", "eta": 0.0},
        training={"dataset": "mnist", "epochs": 20})
    m, sig, pub = sign_manifest(manifest)
    return m, sig, pub


def test_manifest_schema(signed):
    """Required: a schema test on the provenance manifest."""
    m, _sig, _pub = signed

    assert REQUIRED_TOP_LEVEL <= set(m)
    assert m["signature_alg"] == "Ed25519"

    binding = m["content_binding"]
    assert binding["alg"] == "sha256"
    assert len(binding["value"]) == 64

    labels = [a["label"] for a in m["assertions"]]
    assert "c2pa.actions" in labels
    assert "genstudio.generation" in labels

    action = m["assertions"][0]["data"]["actions"][0]
    assert action["action"] == "c2pa.created"
    # The IPTC vocabulary term for "a trained model made this". Asserting
    # the exact string matters: a verifier looking for AI-generated
    # content searches for this value, not for prose.
    assert action["digitalSourceType"].endswith("trainedAlgorithmicMedia")

    gen = next(a for a in m["assertions"]
               if a["label"] == "genstudio.generation")["data"]
    assert gen["seed"] == 1234
    assert gen["denoising_steps"] == 50
    assert gen["model_family"] == "ddpm"


def test_signature_verifies(signed):
    m, sig, pub = signed
    assert verify_manifest(m, sig) is True
    assert verify_manifest(m, sig, pub) is True


def test_tampering_with_any_field_breaks_the_signature(signed):
    """Change anything at all and verification must fail.

    Each of these is a plausible lie: a different image, a different
    model, a different seed. None of them survive.
    """
    m, sig, _pub = signed

    for mutate in (
        lambda d: d.__setitem__("content_binding",
                                {"alg": "sha256", "value": "b" * 64}),
        lambda d: d["assertions"][1]["data"].__setitem__("seed", 9999),
        lambda d: d["assertions"][1]["data"].__setitem__("model_family",
                                                         "vae"),
        lambda d: d.__setitem__("created_at", "2020-01-01T00:00:00Z"),
    ):
        bad = copy.deepcopy(m)
        mutate(bad)
        assert verify_manifest(bad, sig) is False


def test_a_signature_cannot_be_lifted_onto_another_manifest(signed):
    m, sig, _pub = signed
    other = build_manifest(sample_hash="c" * 64, model_family="vae",
                           run_id=1, seed=5, parameters={}, training={})
    other, _s, _p = sign_manifest(other)
    assert verify_manifest(other, sig) is False


def test_a_wrong_public_key_does_not_verify(signed):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    m, sig, _pub = signed
    stranger = ed25519.Ed25519PrivateKey.generate().public_key()
    raw = stranger.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw)
    assert verify_manifest(m, sig, base64.b64encode(raw).decode()) is False


def test_content_binding_checks_the_actual_bytes():
    """Signature validity and content match are separate questions.

    A valid signature on a manifest whose hash does not match the image
    you hold means the statement is authentic and about a DIFFERENT
    image. A verifier has to be able to tell that apart from a forgery.
    """
    data = b"some png bytes"
    m = build_manifest(sample_hash=hashlib.sha256(data).hexdigest(),
                       model_family="vae", run_id=1, seed=1,
                       parameters={}, training={})
    assert verify_content(m, data) is True
    assert verify_content(m, data + b"!") is False


def test_canonicalisation_is_stable_under_key_order():
    """The signature covers canonical bytes, not a dict.

    A manifest that round-trips through Postgres jsonb comes back with
    its keys in a different order. If canonicalisation were not
    order-independent, every stored manifest would fail verification and
    the failure would look like tampering.
    """
    a = {"z": 1, "a": {"c": 3, "b": [1, 2]}}
    b = {"a": {"b": [1, 2], "c": 3}, "z": 1}
    assert canonical(a) == canonical(b)