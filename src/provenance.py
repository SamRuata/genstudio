"""C2PA-style provenance manifests: build, sign, verify.

A manifest is a signed statement about one generated image. It records
what produced the image, from what, with which settings, and commits to
the exact bytes by their SHA-256 hash.

WHAT IT PROVES. If a manifest verifies against our published public key,
then: this service issued this statement, the statement has not been
altered since signing, and the image you hold hashes to the value the
statement names. Because the DDPM sampler is deterministic at eta = 0,
the recorded seed and step count also constitute a reproduction recipe --
anyone with the checkpoint can regenerate the image and confirm it.

WHAT IT DOES NOT PROVE, and the README expands on each:

  * Nothing about an image whose hash differs. Change one pixel and the
    commitment fails. That is correct behaviour, and it means provenance
    is destroyed by ordinary operations like resizing or re-encoding --
    a screenshot of a signed image carries no provenance at all.
  * Nothing about who we are. Anyone can generate a keypair. Binding a
    key to a real identity needs a certificate chain and a trust list,
    which this project does not have.
  * Nothing about images with no manifest. Absence of provenance is not
    evidence of anything. This is the asymmetry at the heart of the whole
    approach: it can mark the honest, not catch the dishonest.
  * Nothing about truthfulness. A signed manifest saying "this is
    algorithmically generated" is a claim WE make about our own output.
    A bad actor signs their own lies just as validly.

The assertion labels and digitalSourceType value follow the C2PA
vocabulary so the shape is familiar to anyone who has read the spec. This
is deliberately "C2PA-style" and not a conformant C2PA claim: there is no
certificate chain, no JUMBF embedding in the file, and no trust list.
Calling it conformant would be the exact kind of overclaim this product
is supposed to be arguing against.
"""
from __future__ import annotations

import base64
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

SIGNATURE_ALG = "Ed25519"
CLAIM_GENERATOR = "GenStudio/1.0"


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
def load_private_key():
    from cryptography.hazmat.primitives.asymmetric import ed25519

    raw = os.environ.get("SIGNING_PRIVATE_KEY", "").strip()
    if not raw:
        raise RuntimeError(
            "SIGNING_PRIVATE_KEY is not set -- run `python -m src.keys` and "
            "paste the result into .env")
    return ed25519.Ed25519PrivateKey.from_private_bytes(base64.b64decode(raw))


def public_key_b64(private=None) -> str:
    from cryptography.hazmat.primitives import serialization

    private = private or load_private_key()
    return base64.b64encode(private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw)).decode()


def key_id() -> str:
    return os.environ.get("SIGNING_KEY_ID", "genstudio-ed25519-1")


# ---------------------------------------------------------------------------
# Canonical serialisation
# ---------------------------------------------------------------------------
def canonical(manifest: Dict) -> bytes:
    """The exact bytes that get signed.

    Sorted keys and no incidental whitespace, so that re-serialising a
    manifest anywhere -- a different language, a different JSON library,
    a round trip through Postgres jsonb -- produces the identical byte
    string. Without this, a verifier that formats JSON differently from
    the signer rejects every valid signature, and the failure looks like
    tampering rather than a formatting mismatch.
    """
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Build and sign
# ---------------------------------------------------------------------------
def build_manifest(sample_hash: str, model_family: str, run_id: int,
                   seed: int, parameters: Dict,
                   training: Optional[Dict] = None,
                   image_format: str = "image/png") -> Dict:
    """Assemble the unsigned manifest for one generated image."""
    return {
        "claim_generator": CLAIM_GENERATOR,
        "instance_id": f"urn:uuid:{uuid.uuid4()}",
        "format": image_format,
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z"),

        # The commitment. Everything else in the manifest is a claim about
        # the bytes that hash to this value, and about nothing else.
        "content_binding": {"alg": "sha256", "value": sample_hash},

        "assertions": [
            {
                # The standard C2PA way of saying "a machine made this".
                # trainedAlgorithmicMedia is the vocabulary's term for
                # output of a model trained on data, as opposed to
                # compositeWithTrainedAlgorithmicMedia for an edit.
                "label": "c2pa.actions",
                "data": {"actions": [{
                    "action": "c2pa.created",
                    "softwareAgent": f"{CLAIM_GENERATOR} ({model_family})",
                    "digitalSourceType":
                        "http://cv.iptc.org/newscodes/digitalsourcetype/"
                        "trainedAlgorithmicMedia",
                }]},
            },
            {
                # Our own assertion: enough to regenerate the image.
                "label": "genstudio.generation",
                "data": {"model_family": model_family, "run_id": run_id,
                         "seed": seed, **parameters},
            },
            {
                "label": "genstudio.training",
                "data": training or {},
            },
        ],
    }


def sign_manifest(manifest: Dict, private=None) -> Tuple[Dict, str, str]:
    """Returns (manifest with key metadata, signature_b64, public_key_b64).

    The signature covers the manifest INCLUDING its key identifiers, so a
    signature cannot be lifted onto a manifest claiming a different key.
    """
    private = private or load_private_key()
    signed = dict(manifest)
    signed["signature_alg"] = SIGNATURE_ALG
    signed["public_key_id"] = key_id()
    signed["public_key"] = public_key_b64(private)

    sig = private.sign(canonical(signed))
    return signed, base64.b64encode(sig).decode(), signed["public_key"]


def verify_manifest(manifest: Dict, signature_b64: str,
                    public_b64: Optional[str] = None) -> bool:
    """True when the signature matches the manifest under the given key.

    Verification needs no secret, which is the property that makes this
    worth doing at all: a stranger checks the claim without asking the
    claimant for permission.
    """
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import ed25519

    pub = public_b64 or manifest.get("public_key")
    if not pub:
        return False
    try:
        key = ed25519.Ed25519PublicKey.from_public_bytes(
            base64.b64decode(pub))
        key.verify(base64.b64decode(signature_b64), canonical(manifest))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def verify_content(manifest: Dict, image_bytes: bytes) -> bool:
    """True when the image hashes to what the manifest committed to.

    Separate from signature verification on purpose. A valid signature on
    a manifest whose hash does not match the image you are holding means
    the statement is authentic and about a DIFFERENT image -- which is a
    completely different situation from a forged manifest, and a verifier
    should be able to tell them apart.
    """
    import hashlib

    claimed = manifest.get("content_binding", {}).get("value")
    return bool(claimed) and hashlib.sha256(image_bytes).hexdigest() == claimed