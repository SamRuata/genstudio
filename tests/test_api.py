"""Service contract: validation, degradation, and the privacy rule."""
from __future__ import annotations

import pytest


def test_healthz_is_cheap(api):
    client, _m, _db = api
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert "uptime_seconds" in body


def test_version_publishes_the_public_key(api):
    """The public key must be reachable without asking us for anything.

    Verification that requires permission from the claimant is not
    verification.
    """
    client, _m, _db = api
    body = client.get("/version").json()
    assert body["signing"]["algorithm"] == "Ed25519"
    assert body["signing"]["available"] is True
    assert len(body["signing"]["public_key"]) > 20


def test_metrics_includes_the_caveats(api):
    """The caveats ship with the numbers.

    FID on MNIST is far outside Inception's training distribution, and a
    metrics endpoint that reported the figure without saying so would be
    technically accurate and practically misleading.
    """
    client, _m, _db = api
    body = client.get("/metrics").json()
    assert "dataset_card" in body
    assert "fid" in body["metric_caveats"]
    assert "inception_score" in body["metric_caveats"]


@pytest.mark.parametrize("payload", [{"n": 0}, {"n": 999}])
def test_batch_size_is_validated(api, payload):
    client, _m, _db = api
    assert client.post("/sample_vae", json=payload).status_code == 422


def test_rubbish_upload_is_rejected_not_crashed(api):
    client, _m, _db = api
    r = client.post("/reconstruct_vae", json={"image_b64": "not base64!!"})
    assert r.status_code == 422


def test_database_outage_still_returns_images(api, monkeypatch):
    """Required: a realistic external-dependency outage path.

    Supabase being unreachable costs the audit trail, not the product.
    The caller still gets their image and a signed manifest -- signing
    happens in-process and needs no database -- and the response says
    plainly that it was not logged rather than implying it was.
    """
    client, m, _db = api

    def boom():
        raise RuntimeError("supabase unreachable")

    monkeypatch.setattr(m, "supabase", boom)

    body = client.post("/sample_vae", json={"n": 2, "seed": 11})
    assert body.status_code == 200
    data = body.json()

    assert len(data["images_b64"]) == 2
    assert data["logged"] is False
    assert data["sample_ids"] == [None, None]
    assert len(data["manifests"]) == 2        # signing is unaffected
    assert m.METRICS["log_failures"] >= 1


def test_samples_endpoint_surfaces_the_outage_honestly(api, monkeypatch):
    """A read that cannot be served must fail, not return an empty list.

    An empty audit trail and an unreachable audit trail look identical to
    a user, and they mean opposite things.
    """
    client, m, _db = api

    def boom():
        raise RuntimeError("supabase unreachable")

    monkeypatch.setattr(m, "supabase", boom)
    assert client.get("/samples").status_code == 503


def test_no_image_bytes_are_ever_written_to_the_database(api):
    """The rule the schema exists to enforce, checked at the boundary.

    At 28x28 a full-resolution "thumbnail" would be byte-identical to the
    delivered image, so the 4 KB cap alone does not make the claim true.
    This asserts the stronger property: what is stored is strictly
    smaller than, and different from, the artifact the manifest commits
    to.
    """
    client, _m, db = api
    body = client.post("/sample_vae", json={"n": 2, "seed": 5}).json()
    rows = db.store["samples"]
    assert len(rows) == 2

    for row, image in zip(rows, body["images_b64"]):
        assert row.get("thumbnail_b64") is not None
        assert len(row["thumbnail_b64"]) <= 4096

        # Not a copy of the artifact, and not merely re-encoded: smaller.
        assert row["thumbnail_b64"] != image
        assert len(row["thumbnail_b64"]) < len(image)

        # And the image must not appear anywhere in the row, under any key.
        blob = " ".join(str(v) for v in row.values())
        assert image not in blob

        assert len(row["sample_hash"]) == 64