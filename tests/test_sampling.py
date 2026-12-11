"""Shape and determinism: the two claims about the models themselves."""
from __future__ import annotations

import base64
import hashlib
import io

import pytest


def decode(b64: str):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(b64)))


def test_sample_vae_shape(api):
    """Required: a shape test on /sample_vae.

    Asked at three levels, because each can break independently: the
    right number of items in the response, the right pixel dimensions,
    and the right channel count. A model that silently returned RGB
    would still pass the first two.
    """
    client, _m, _db = api
    n = 5
    body = client.post("/sample_vae", json={"n": n, "seed": 42}).json()

    assert len(body["images_b64"]) == n
    assert len(body["hashes"]) == n
    assert len(body["manifests"]) == n

    for b64 in body["images_b64"]:
        img = decode(b64)
        assert img.size == (28, 28)
        assert img.mode == "L"          # single channel, not RGB


def test_sample_vae_hashes_match_the_bytes(api):
    """The hash in the response must be of the image in the response.

    This is the join between the picture and its provenance. If they can
    drift apart -- a re-encode after hashing, say -- then every manifest
    is a signed statement about an image nobody has.
    """
    client, _m, _db = api
    body = client.post("/sample_vae", json={"n": 3, "seed": 7}).json()

    for b64, claimed in zip(body["images_b64"], body["hashes"]):
        assert hashlib.sha256(base64.b64decode(b64)).hexdigest() == claimed


def test_sample_ddpm_is_deterministic_under_a_fixed_seed(api):
    """Required: a determinism test on /sample_ddpm.

    The sampler runs at eta = 0, which makes the reverse process
    deterministic given the starting noise. That is not a detail: the
    provenance manifest records a seed and a step count and claims they
    reproduce the image. If this test fails, that claim is false and the
    manifest is overstating what it knows.
    """
    client, _m, _db = api
    req = {"n": 2, "steps": 4, "seed": 1234}

    first = client.post("/sample_ddpm", json=req).json()
    second = client.post("/sample_ddpm", json=req).json()

    assert first["hashes"] == second["hashes"]
    assert first["images_b64"] == second["images_b64"]


def test_a_different_seed_gives_a_different_image(api):
    """Determinism must not be achieved by ignoring the seed.

    Without this, a service that returned the same constant image every
    time would pass the test above perfectly.
    """
    client, _m, _db = api
    a = client.post("/sample_ddpm",
                    json={"n": 1, "steps": 4, "seed": 1}).json()
    b = client.post("/sample_ddpm",
                    json={"n": 1, "steps": 4, "seed": 2}).json()
    assert a["hashes"] != b["hashes"]


def test_step_count_changes_the_image(api):
    """The same seed at a different step count is a different image.

    Which is why the manifest records BOTH. A reproduction instruction
    that omitted the step count would not reproduce anything.
    """
    client, _m, _db = api
    a = client.post("/sample_ddpm",
                    json={"n": 1, "steps": 4, "seed": 99}).json()
    b = client.post("/sample_ddpm",
                    json={"n": 1, "steps": 8, "seed": 99}).json()
    assert a["hashes"] != b["hashes"]


def test_interpolation_returns_the_requested_path(api):
    client, _m, _db = api
    body = client.post("/sample_vae", json={
        "interpolate": {"seed_a": 1, "seed_b": 2, "steps": 6}}).json()

    assert len(body["images_b64"]) == 6
    alphas = [m["assertions"][1]["data"]["alpha"] for m in body["manifests"]]
    assert alphas == sorted(alphas)
    assert alphas[0] == pytest.approx(0.0)
    assert alphas[-1] == pytest.approx(1.0)


def test_reconstruct_logs_nothing(api):
    """The upload endpoint must not write to the database at all.

    Not a thumbnail, not a hash row, nothing. A user's own handwriting is
    theirs, and the only defensible amount of it to keep is none.
    """
    client, _m, db = api
    before = len(db.store.get("samples", []))

    sample = client.post("/sample_vae", json={"n": 1, "seed": 3}).json()
    after_sample = len(db.store.get("samples", []))
    assert after_sample == before + 1       # sampling does log

    body = client.post("/reconstruct_vae",
                       json={"image_b64": sample["images_b64"][0]}).json()

    assert len(db.store.get("samples", [])) == after_sample
    assert "input_hash" in body and len(body["input_hash"]) == 64
    assert decode(body["reconstruction_b64"]).size == (28, 28)