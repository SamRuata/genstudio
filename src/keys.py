"""Generate the Ed25519 keypair used to sign provenance manifests.

Run once:  python -m src.keys
Then paste the two printed lines into .env (and later into Render's
environment variables).

WHY Ed25519. Signatures are 64 bytes and verification is fast and has no
parameter choices to get wrong -- no curve selection, no padding mode, no
hash negotiation. C2PA permits several algorithms; this is the least
error-prone of them.

WHAT THE KEY SEPARATION MEANS. The private key signs and lives only in
the service's environment. The public key is published in every manifest
response, so a stranger can verify a signature without asking us for
anything. That asymmetry is the entire point: verification must not
require trusting the party who made the claim.

What it still does not give you is a reason to trust the KEY. Anyone can
generate a keypair and sign anything. A real C2PA deployment binds the
key to an identity through a certificate chain rooted in a trust list
this project has no access to. The README says so plainly rather than
implying more assurance than exists.
"""
from __future__ import annotations

import base64


def main() -> int:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    private = ed25519.Ed25519PrivateKey.generate()
    public = private.public_key()

    priv_raw = private.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption())
    pub_raw = public.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw)

    priv_b64 = base64.b64encode(priv_raw).decode()
    pub_b64 = base64.b64encode(pub_raw).decode()

    print("Add these to .env (and to Render's environment variables):\n")
    print(f"SIGNING_PRIVATE_KEY={priv_b64}")
    print("SIGNING_KEY_ID=genstudio-ed25519-1")
    print("\nThe public key is derived from the private one at startup, so "
          "it does not need to be stored:")
    print(f"  public (base64) {pub_b64}")
    print("\nThe private key is a credential. It belongs in .env and in "
          "Render only -- never in the repository, never in Streamlit "
          "secrets, never in a response body.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())