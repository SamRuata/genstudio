"""GenStudio serving tier.

Eight endpoints: /sample_vae, /sample_ddpm, /reconstruct_vae, /samples,
/metrics, /provenance/{sample_id}, /healthz, /version.

WHAT THIS SERVICE IS FOR. Generating an image is the easy half. The
reason this exists is the other half: every image it produces is logged
with a signed statement of where it came from, and that statement can be
checked by anyone holding the public key, without asking us.

THREE RULES THE CODE ENFORCES.

1. The database never holds a generated image. It holds a SHA-256 of the
   exact PNG bytes returned to the caller, the parameters that would
   reproduce it, and a thumbnail the schema caps at 4 KB. The cap is a
   CHECK constraint, not a convention, so exceeding it is a failed insert
   rather than a silent policy drift.

2. The hash is of the bytes actually delivered. Hashing an intermediate
   tensor, or re-encoding the PNG anywhere between hashing and returning,
   would produce manifests that fail verification against the image the
   user is holding. One encoder, one hash, one response.

3. /reconstruct_vae logs the hash of the UPLOADED image and nothing else.
   A user who uploads their own handwriting has not consented to us
   keeping it, and a thumbnail of someone's input is a copy of their
   input.

MEMORY. Both models together are about 6 MB of weights, so unlike the
previous products in this course there is no registry, no swapping and no
quantization. They load once and stay. The constraint that shaped
everything else here was never RAM -- it was sampling time: 144 ms per
DDPM image at 50 steps on a free-tier CPU, against 0.09 ms for the VAE.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.common import tensor_to_png_bytes, thumbnail_b64
from src.provenance import (build_manifest, key_id, public_key_b64,
                            sign_manifest, verify_manifest)
# uvicorn does not read .env, so without this nothing below sees
# SUPABASE_URL or SIGNING_PRIVATE_KEY and every signing call fails. On
# Render the variables come from the dashboard and this is a no-op.
from dotenv import load_dotenv

load_dotenv()
ENVIRONMENT = os.environ.get("ENVIRONMENT", "local")
GIT_SHA = os.environ.get("RENDER_GIT_COMMIT", "")[:7]
MAX_BATCH = int(os.environ.get("MAX_BATCH", "16"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "200"))
DEFAULT_STEPS = int(os.environ.get("DEFAULT_STEPS", "50"))

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
torch.set_grad_enabled(False)

app = FastAPI(
    title="GenStudio",
    description=("A VAE and a DDPM on MNIST, with a signed provenance "
                 "manifest for every image generated."),
    version="1.0.0",
)

METRICS = {"requests": 0, "samples_generated": 0, "manifests_signed": 0,
           "errors": 0, "log_failures": 0, "started_at": time.time()}


# ---------------------------------------------------------------------------
# Models, loaded once
# ---------------------------------------------------------------------------
class Models:
    """Both generators plus their diffusion schedule.

    Loaded lazily so that Render's health check answers before the
    weights are read, and kept resident afterwards because 6 MB of
    parameters does not need managing.
    """

    def __init__(self) -> None:
        self.vae = None
        self.ddpm = None
        self.diffusion = None
        self.load_ms = 0.0
        self.vae_config: Dict = {}
        self.ddpm_config: Dict = {}

    def ready(self) -> bool:
        return self.vae is not None and self.ddpm is not None

    def load(self) -> float:
        if self.ready():
            return 0.0
        t0 = time.time()

        from src.common import CKPT_DIR
        from src.ddpm import Diffusion, UNet
        from src.vae import ConvVAE

        ck = torch.load(CKPT_DIR / "vae.pt", map_location="cpu",
                        weights_only=False)
        self.vae_config = ck["config"]
        self.vae = ConvVAE(ck["config"]["latent_dim"])
        self.vae.load_state_dict(ck["state_dict"])
        self.vae.eval()

        ck = torch.load(CKPT_DIR / "ddpm.pt", map_location="cpu",
                        weights_only=False)
        self.ddpm_config = ck["config"]
        self.ddpm = UNet(ck["config"]["base"])
        self.ddpm.load_state_dict(ck["state_dict"])
        self.ddpm.eval()
        self.diffusion = Diffusion(ck["config"]["timesteps"])

        self.load_ms = (time.time() - t0) * 1000
        return self.load_ms


MODELS = Models()


# ---------------------------------------------------------------------------
# Supabase. Logging is best-effort; it must never fail a generation.
# ---------------------------------------------------------------------------
_client = None
_run_ids: Dict[str, Optional[int]] = {}


def supabase():
    global _client
    if _client is None:
        from supabase import create_client

        url = os.environ.get("SUPABASE_URL")
        key = os.environ.get("SUPABASE_SERVICE_KEY")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_KEY unset")
        _client = create_client(url, key)
    return _client


def run_id_for(family: str) -> Optional[int]:
    """The runs row whose checkpoint this service is serving.

    Every sample points at the run that produced it. Without that, a
    sample logged today is uninterpretable once a second model exists.
    """
    if family in _run_ids:
        return _run_ids[family]
    try:
        res = (supabase().table("runs").select("id")
               .eq("model_family", family)
               .order("created_at", desc=True).limit(1).execute())
        _run_ids[family] = int(res.data[0]["id"]) if res.data else None
    except Exception:
        _run_ids[family] = None
    return _run_ids[family]


def run_row(family: str) -> Dict:
    try:
        res = (supabase().table("runs").select("*")
               .eq("model_family", family)
               .order("created_at", desc=True).limit(1).execute())
        return res.data[0] if res.data else {}
    except Exception:
        return {}


def persist(rows: List[Dict], manifests: List[Dict]) -> List[Optional[int]]:
    """Insert samples, then one signed manifest per sample.

    Returns the sample ids, or a list of Nones when the database is
    unreachable. A failure here degrades the audit trail; it must not
    turn a successful generation into an error for the caller.
    """
    try:
        client = supabase()
        res = client.table("samples").insert(rows).execute()
        ids = [int(r["id"]) for r in (res.data or [])]
        if not ids:
            return [None] * len(rows)

        payload = []
        for sid, m in zip(ids, manifests):
            payload.append({
                "sample_id": sid,
                "signed_manifest_json": m["manifest"],
                "signature": m["signature"],
                "signature_alg": m["manifest"]["signature_alg"],
                "public_key_id": m["manifest"]["public_key_id"],
            })
        client.table("provenance_manifests").insert(payload).execute()
        METRICS["manifests_signed"] += len(payload)
        return ids
    except Exception:
        METRICS["log_failures"] += 1
        return [None] * len(rows)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class Interpolation(BaseModel):
    seed_a: int = Field(..., description="seed for the first endpoint latent")
    seed_b: int = Field(..., description="seed for the second endpoint latent")
    steps: int = Field(8, ge=2, le=16,
                       description="images along the path, inclusive")


class SampleVAERequest(BaseModel):
    n: int = Field(8, ge=1, le=64)
    seed: Optional[int] = None
    interpolate: Optional[Interpolation] = None


class SampleDDPMRequest(BaseModel):
    n: int = Field(4, ge=1, le=16)
    steps: int = Field(DEFAULT_STEPS, ge=2, le=400)
    seed: Optional[int] = None
    return_trajectory: bool = False


class ReconstructRequest(BaseModel):
    image_b64: str = Field(..., description="a PNG or JPEG, base64 encoded")


def new_seed() -> int:
    return int(torch.randint(0, 2 ** 31 - 1, (1,)).item())


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z")


def ensure_loaded() -> float:
    try:
        return MODELS.load()
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=503,
                            detail=f"models failed to load: {exc}")


def encode_and_record(images: torch.Tensor, family: str, run: Optional[int],
                      seeds: List[int], params: List[Dict],
                      latent_summaries: List[Optional[Dict]],
                      training: Dict, latency_ms: float) -> Dict:
    """PNG-encode each image once, hash those bytes, sign, and log.

    The ordering is the whole contract: encode -> hash -> sign -> return
    the same bytes. Any re-encoding between the hash and the response
    would produce a manifest that fails to verify against what the user
    actually received.
    """
    out_images: List[str] = []
    rows: List[Dict] = []
    manifests: List[Dict] = []

    for i in range(images.size(0)):
        png = tensor_to_png_bytes(images[i])
        digest = hashlib.sha256(png).hexdigest()
        out_images.append(base64.b64encode(png).decode())

        manifest = build_manifest(
            sample_hash=digest, model_family=family, run_id=run or -1,
            seed=seeds[i], parameters=params[i], training=training)
        signed, signature, _ = sign_manifest(manifest)
        manifests.append({"manifest": signed, "signature": signature})

        rows.append({
            "run_id": run,
            "sample_hash": digest,
            "generation_seed": seeds[i],
            "denoising_steps": params[i].get("denoising_steps"),
            "latent_summary": latent_summaries[i],
            "thumbnail_b64": thumbnail_b64(images[i]),
            "width": int(images.shape[-1]),
            "height": int(images.shape[-2]),
            "latency_ms": round(latency_ms / max(images.size(0), 1), 2),
            "environment": ENVIRONMENT,
        })

    ids = persist(rows, manifests) if run is not None else [None] * len(rows)
    METRICS["samples_generated"] += len(rows)

    return {
        "images_b64": out_images,
        "sample_ids": ids,
        "hashes": [r["sample_hash"] for r in rows],
        "seeds": seeds,
        "manifests": [m["manifest"] for m in manifests],
        "signatures": [m["signature"] for m in manifests],
        "logged": all(i is not None for i in ids),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/healthz")
def healthz() -> Dict:
    """Liveness. Touches neither model nor database."""
    return {
        "status": "ok",
        "models_loaded": MODELS.ready(),
        "environment": ENVIRONMENT,
        "uptime_seconds": round(time.time() - METRICS["started_at"], 1),
    }


@app.get("/version")
def version() -> Dict:
    signing_ok = True
    try:
        pub = public_key_b64()
    except Exception as exc:
        pub, signing_ok = f"unavailable: {exc}", False

    return {
        "service": "GenStudio",
        "version": app.version,
        "dataset": "mnist",
        "models_loaded": MODELS.ready(),
        "vae_config": MODELS.vae_config,
        "ddpm_config": MODELS.ddpm_config,
        "model_load_ms": MODELS.load_ms,
        "signing": {"algorithm": "Ed25519", "key_id": key_id(),
                    "public_key": pub, "available": signing_ok},
        "limits": {"max_batch": MAX_BATCH, "max_denoising_steps": MAX_STEPS,
                   "default_denoising_steps": DEFAULT_STEPS},
        "git_sha": GIT_SHA or None,
        "environment": ENVIRONMENT,
        "torch": torch.__version__,
        "served_at": now_iso(),
    }


@app.get("/metrics")
def metrics() -> Dict:
    """FID, Inception Score and the dataset card, read from `runs`.

    The numbers are not computed here -- evaluating FID needs Inception
    and 1,000 samples per model, which is an offline job. This endpoint
    reports what was measured and recorded, which is the only honest
    thing a serving tier can do about an expensive metric.
    """
    try:
        res = (supabase().table("runs")
               .select("id,model_family,name,dataset,hyperparameters,fid,"
                       "fid_ci_low,fid_ci_high,inception_score,"
                       "inception_score_std,n_eval_samples,"
                       "training_duration_s,epochs,n_params,final_loss,"
                       "seed,device,notes,created_at")
               .order("created_at").execute())
        runs = res.data or []
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"run store unavailable: {exc}")

    return {
        "runs": runs,
        "dataset_card": {
            "name": "MNIST",
            "source": "LeCun et al., via torchvision",
            "content": "70,000 grayscale images of handwritten digits 0-9",
            "resolution": "28x28, single channel",
            "split_used_for_training": "60,000 train",
            "split_used_for_evaluation": "held-out test images",
            "licence": "Creative Commons Attribution-Share Alike 3.0",
            "why_this_dataset": (
                "Small enough to train both models to convergence on a "
                "laptop CPU, which keeps the whole comparison reproducible "
                "by anyone reading the report."),
        },
        "metric_caveats": {
            "fid": ("Inception was trained on 1,000 classes of colour "
                    "photographs. A 28x28 grayscale digit upsampled to "
                    "299x299 is far outside that distribution, so absolute "
                    "FID values here are not comparable to published "
                    "numbers on natural-image datasets. FID is also biased "
                    "upward at smaller sample sizes -- see the bias curve "
                    "in the README."),
            "inception_score": ("IS measures whether a classifier is "
                                "confident and whether predictions spread "
                                "across classes. No ImageNet class is a "
                                "handwritten digit, so the class "
                                "distribution is diffuse for every model "
                                "here and IS separates them barely at all."),
        },
        "environment": ENVIRONMENT,
    }


@app.post("/sample_vae")
def sample_vae(req: SampleVAERequest) -> Dict:
    """Random samples, or a walk between two latents.

    Interpolation is the demonstration that a VAE has a *structured*
    latent space rather than a lookup table: the midpoint between two
    codes decodes to something between two digits, which is only true
    because the KL term kept the posterior close to the prior everywhere.
    """
    METRICS["requests"] += 1
    load_ms = ensure_loaded()
    run = run_id_for("vae")
    cfg = MODELS.vae_config
    dim = int(cfg.get("latent_dim", 16))

    t0 = time.time()
    try:
        if req.interpolate:
            spec = req.interpolate
            g_a = torch.Generator().manual_seed(int(spec.seed_a))
            g_b = torch.Generator().manual_seed(int(spec.seed_b))
            z_a = torch.randn((1, dim), generator=g_a)
            z_b = torch.randn((1, dim), generator=g_b)

            alphas = torch.linspace(0, 1, spec.steps).view(-1, 1)
            z = (1 - alphas) * z_a + alphas * z_b
            images = MODELS.vae.decode_latent(z)

            seeds = [int(spec.seed_a)] * spec.steps
            params = [{"mode": "interpolation", "alpha": float(a),
                       "seed_a": spec.seed_a, "seed_b": spec.seed_b,
                       "latent_dim": dim} for a in alphas.flatten()]
            latents = [{"norm": float(z[i].norm()), "dim": dim,
                        "alpha": float(alphas[i]),
                        "endpoints": [spec.seed_a, spec.seed_b]}
                       for i in range(z.size(0))]
        else:
            n = min(req.n, MAX_BATCH)
            seed = req.seed if req.seed is not None else new_seed()
            g = torch.Generator().manual_seed(int(seed))
            z = torch.randn((n, dim), generator=g)
            images = MODELS.vae.decode_latent(z)

            seeds = [int(seed)] * n
            params = [{"mode": "prior_sample", "index_in_batch": i,
                       "latent_dim": dim} for i in range(n)]
            latents = [{"norm": float(z[i].norm()), "dim": dim}
                       for i in range(n)]
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500,
                            detail=f"sampling failed: {exc}")

    latency_ms = (time.time() - t0) * 1000
    row = run_row("vae")
    out = encode_and_record(
        images, "vae", run, seeds, params, latents,
        training={"dataset": "mnist", "epochs": row.get("epochs"),
                  "n_params": row.get("n_params"),
                  "objective": "ELBO (bernoulli recon + analytic KL)"},
        latency_ms=latency_ms)

    return {**out, "model_family": "vae", "run_id": run,
            "latency_ms": round(latency_ms, 2), "load_ms": round(load_ms, 2),
            "environment": ENVIRONMENT}


@app.post("/sample_ddpm")
def sample_ddpm(req: SampleDDPMRequest) -> Dict:
    """Samples, with the number of denoising steps under the caller's control.

    The step count is the quality/speed dial. It is also recorded in the
    manifest, because at eta = 0 the sampler is deterministic and the
    pair (seed, steps) is a complete reproduction instruction -- change
    the step count and you get a different image from the same seed.
    """
    METRICS["requests"] += 1
    load_ms = ensure_loaded()
    run = run_id_for("ddpm")
    steps = max(2, min(req.steps, MAX_STEPS))
    n = min(req.n, MAX_BATCH)
    seed = req.seed if req.seed is not None else new_seed()

    t0 = time.time()
    try:
        g = torch.Generator().manual_seed(int(seed))
        images, traj = MODELS.diffusion.sample(
            MODELS.ddpm, n, steps=steps, generator=g, eta=0.0,
            capture_every=max(1, steps // 8) if req.return_trajectory else 0)
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500,
                            detail=f"sampling failed: {exc}")
    latency_ms = (time.time() - t0) * 1000

    seeds = [int(seed)] * n
    params = [{"mode": "ancestral", "denoising_steps": steps,
               "sampler": "ddim", "eta": 0.0, "deterministic": True,
               "index_in_batch": i} for i in range(n)]

    row = run_row("ddpm")
    out = encode_and_record(
        images, "ddpm", run, seeds, params, [None] * n,
        training={"dataset": "mnist", "epochs": row.get("epochs"),
                  "n_params": row.get("n_params"),
                  "timesteps": MODELS.ddpm_config.get("timesteps"),
                  "schedule": MODELS.ddpm_config.get("schedule"),
                  "objective": "epsilon-prediction MSE"},
        latency_ms=latency_ms)

    trajectory = []
    if req.return_trajectory and traj:
        # The first image's path only. The trajectory is a teaching aid,
        # not a product of its own, and is deliberately not hashed or
        # signed: the delivered artefact is the final image.
        trajectory = [base64.b64encode(
            tensor_to_png_bytes(step[0])).decode() for step in traj]

    return {**out, "model_family": "ddpm", "run_id": run,
            "denoising_steps": steps, "trajectory_b64": trajectory,
            "latency_ms": round(latency_ms, 2),
            "ms_per_image": round(latency_ms / max(n, 1), 2),
            "load_ms": round(load_ms, 2), "environment": ENVIRONMENT}


@app.post("/reconstruct_vae")
def reconstruct_vae(req: ReconstructRequest) -> Dict:
    """Encode an uploaded image and decode it again.

    ONLY the hash of the input is logged. No thumbnail, no pixels, no
    latent vector. A user who uploads their own handwriting has not
    agreed to us keeping it, and a 4 KB thumbnail of their input is a
    copy of their input. The reconstruction is returned to them and
    forgotten.
    """
    METRICS["requests"] += 1
    load_ms = ensure_loaded()

    try:
        raw = base64.b64decode(req.image_b64)
    except Exception:
        raise HTTPException(status_code=422, detail="image_b64 is not base64")

    try:
        from PIL import Image

        pil = Image.open(io.BytesIO(raw)).convert("L").resize(
            (28, 28), Image.BILINEAR)
    except Exception as exc:
        raise HTTPException(status_code=422,
                            detail=f"could not read the image: {exc}")

    x = torch.from_numpy(
        np.asarray(pil, dtype=np.float32) / 255.0).view(1, 1, 28, 28)

    t0 = time.time()
    try:
        mu, logvar = MODELS.vae.encode(x)
        recon = torch.sigmoid(MODELS.vae.decode(mu))
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500,
                            detail=f"reconstruction failed: {exc}")
    latency_ms = (time.time() - t0) * 1000

    recon_png = tensor_to_png_bytes(recon[0])
    return {
        "input_hash": hashlib.sha256(raw).hexdigest(),
        "reconstruction_b64": base64.b64encode(recon_png).decode(),
        "reconstruction_hash": hashlib.sha256(recon_png).hexdigest(),
        "latent_norm": float(mu.norm()),
        "latent_dim": int(mu.shape[1]),
        "mean_abs_error": float((recon - x).abs().mean()),
        "latency_ms": round(latency_ms, 2),
        "load_ms": round(load_ms, 2),
        "note": ("Only the SHA-256 of the uploaded image is retained in "
                 "memory for this response. Nothing about this request is "
                 "written to the database."),
        "environment": ENVIRONMENT,
    }


@app.get("/samples")
def samples(limit: int = 24, model_family: Optional[str] = None) -> Dict:
    """Recent samples, joined to their run and their signed manifest."""
    try:
        q = (supabase().table("samples")
             .select("id,run_id,sample_hash,generation_seed,denoising_steps,"
                     "latent_summary,thumbnail_b64,width,height,latency_ms,"
                     "environment,created_at,"
                     "runs(id,model_family,name,fid,inception_score),"
                     "provenance_manifests(id,signature,signature_alg,"
                     "public_key_id,signed_at)")
             .order("created_at", desc=True)
             .limit(max(1, min(limit, 200))))
        if model_family:
            q = q.eq("runs.model_family", model_family)
        res = q.execute()
        rows = res.data or []
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"sample store unavailable: {exc}")

    return {"samples": rows, "count": len(rows), "environment": ENVIRONMENT}


@app.get("/provenance/{sample_id}")
def provenance(sample_id: int) -> Dict:
    """The signed manifest for one sample, plus a verification result.

    The service verifies its own signature here as a convenience, and
    returns the public key so the caller does not have to take that
    result on faith. Self-verification proves nothing on its own -- a
    liar can report success -- which is exactly why the key travels with
    the answer.
    """
    try:
        res = (supabase().table("provenance_manifests")
               .select("*, samples(id,sample_hash,generation_seed,"
                       "denoising_steps,latent_summary,thumbnail_b64,"
                       "created_at,runs(id,model_family,name))")
               .eq("sample_id", sample_id).limit(1).execute())
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"manifest store unavailable: {exc}")

    if not res.data:
        raise HTTPException(status_code=404,
                            detail=f"no manifest for sample {sample_id}")

    row = res.data[0]
    manifest = row["signed_manifest_json"]
    signature = row["signature"]

    valid = verify_manifest(manifest, signature)
    sample = row.get("samples") or {}
    if isinstance(sample, list):
        sample = sample[0] if sample else {}

    return {
        "sample_id": sample_id,
        "manifest": manifest,
        "signature": signature,
        "signature_alg": row["signature_alg"],
        "public_key_id": row["public_key_id"],
        "public_key": manifest.get("public_key"),
        "signature_valid": valid,
        "content_binding": manifest.get("content_binding"),
        "sample": sample,
        "how_to_verify": (
            "Canonicalise the manifest as JSON with sorted keys and no "
            "whitespace, then check the Ed25519 signature against the "
            "public key above. Separately, SHA-256 the PNG you hold and "
            "compare it to content_binding.value. A valid signature with "
            "a mismatched hash means the statement is authentic and about "
            "a different image."),
        "environment": ENVIRONMENT,
    }


@app.get("/", include_in_schema=False)
def root():
    from fastapi.responses import RedirectResponse

    return RedirectResponse(url="/docs")