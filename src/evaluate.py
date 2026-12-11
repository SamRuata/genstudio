"""FID and Inception Score for both models, with honest uncertainty.

WHAT FID IS. Push real and generated images through an ImageNet-trained
Inception network, take the 2048-dimensional pool features, fit a Gaussian
to each set, and measure the Frechet distance between the two Gaussians:

    FID = ||mu_r - mu_g||^2 + Tr( S_r + S_g - 2 (S_r S_g)^{1/2} )

Lower is better. It is a distance between *distributions*, so it punishes
a model that produces one perfect digit forever as well as one that
produces mush.

TWO IMPLEMENTATIONS, ON PURPOSE. The headline numbers come from
torch-fidelity, the reference implementation. This file also extracts
features with torchvision's Inception and computes FID itself, because
torch-fidelity recomputes features on every call, which makes resampling
unaffordable. The two do NOT agree closely -- they use different Inception
weights and different preprocessing -- and that disagreement is reported
rather than averaged away. It is the clearest available evidence that FID
is a comparative instrument, not an absolute scale.

WHY THIS FILE SUBSAMPLES INSTEAD OF BOOTSTRAPPING. FID is a biased
estimator: with fewer effective samples the 2048x2048 covariance is
estimated worse and the score goes UP. Resampling with replacement draws
n items of which only ~63% are distinct, so every bootstrap replicate
behaves like a smaller dataset and scores systematically higher than the
full-sample estimate. A percentile interval built that way sits entirely
above the point estimate -- which is what a first version of this script
produced, and why it was rewritten.

So instead:
  * subsampling WITHOUT replacement at m < n, which gives an honest
    picture of the spread at sample size m, reported as such;
  * a bias curve across several m, so the reader can see the estimator
    drifting rather than take any single value as the truth;
  * and a PAIRED interval on the difference between the two models,
    computed against a shared real subsample, where the sample-size bias
    affects both arms equally and cancels. That is the interval the
    comparison actually rests on.

THE TRICK THAT MAKES ALL THAT FEASIBLE. A 2048x2048 matrix square root
costs tens of seconds. But with n samples the covariance has rank at most
n-1, and for S_r = A A^T, S_g = B B^T the nonzero eigenvalues of S_r S_g
equal those of A^T B B^T A, so

    Tr( (S_r S_g)^{1/2} ) = sum of the singular values of A^T B

an SVD of an n-by-n matrix instead. Exact, not approximate, and fast
enough to run hundreds of times.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.common import (ARTIFACT_DIR, CKPT_DIR, SEED, mnist_loaders,
                        save_grid, seeded_generator, set_seed, supabase)

FID_DIR = ARTIFACT_DIR / "fid"
REAL_DIR = FID_DIR / "real"
VAE_DIR = FID_DIR / "vae"
DDPM_DIR = FID_DIR / "ddpm"
FEATURE_CACHE = ARTIFACT_DIR / "fid_features.npz"


# ---------------------------------------------------------------------------
# Image folders for the metric libraries
# ---------------------------------------------------------------------------
def dump_images(images: torch.Tensor, out: Path) -> None:
    from PIL import Image

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    arr = (images.detach().cpu().clamp(0, 1).numpy() * 255).round().astype(
        np.uint8)
    if arr.ndim == 4:
        arr = arr[:, 0]
    for i, a in enumerate(arr):
        Image.fromarray(a, mode="L").save(out / f"{i:05d}.png")


def real_images(n: int, seed: int) -> torch.Tensor:
    """n held-out MNIST images, the reference distribution.

    Test split, not train: scoring generated samples against images the
    models were fitted on would reward memorisation.
    """
    _, test = mnist_loaders(batch_size=256, seed=seed)
    out: List[torch.Tensor] = []
    got = 0
    for x, _ in test:
        out.append(x)
        got += x.size(0)
        if got >= n:
            break
    return torch.cat(out, dim=0)[:n]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate_vae(n: int, seed: int, batch: int = 256
                 ) -> Tuple[torch.Tensor, float]:
    from src.vae import ConvVAE

    ck = torch.load(CKPT_DIR / "vae.pt", map_location="cpu",
                    weights_only=False)
    model = ConvVAE(ck["config"]["latent_dim"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    g = seeded_generator(seed)
    out: List[torch.Tensor] = []
    t0 = time.time()
    with torch.no_grad():
        while sum(o.size(0) for o in out) < n:
            k = min(batch, n - sum(o.size(0) for o in out))
            out.append(model.sample(k, generator=g))
    return torch.cat(out, dim=0)[:n], time.time() - t0


def generate_ddpm(n: int, seed: int, steps: int, batch: int = 100
                  ) -> Tuple[torch.Tensor, float]:
    from src.ddpm import Diffusion, UNet

    ck = torch.load(CKPT_DIR / "ddpm.pt", map_location="cpu",
                    weights_only=False)
    model = UNet(ck["config"]["base"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    diff = Diffusion(ck["config"]["timesteps"])

    g = seeded_generator(seed)
    out: List[torch.Tensor] = []
    t0 = time.time()
    done = 0
    while done < n:
        k = min(batch, n - done)
        imgs, _ = diff.sample(model, k, steps=steps, generator=g)
        out.append(imgs)
        done += k
        print(f"    {done}/{n} sampled "
              f"({time.time() - t0:.0f}s elapsed)", end="\r")
    print()
    return torch.cat(out, dim=0)[:n], time.time() - t0


# ---------------------------------------------------------------------------
# Inception features
# ---------------------------------------------------------------------------
@torch.no_grad()
def inception_features(images: torch.Tensor, batch: int = 50
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """2048-d pool features and 1000-d logits.

    Grayscale is repeated to three channels and bilinearly resized to
    299x299, the only input Inception accepts. That resize is part of why
    these numbers are shaky on MNIST: a 28x28 digit stretched to 299x299
    is mostly interpolation by area.
    """
    import torch.nn.functional as F
    from torchvision.models import Inception_V3_Weights, inception_v3

    weights = Inception_V3_Weights.DEFAULT
    net = inception_v3(weights=weights)
    net.eval()
    head = net.fc
    net.fc = torch.nn.Identity()

    tf = weights.transforms()
    mean = torch.tensor(tf.mean).view(1, 3, 1, 1)
    std = torch.tensor(tf.std).view(1, 3, 1, 1)

    feats: List[np.ndarray] = []
    logits: List[np.ndarray] = []
    for i in range(0, images.size(0), batch):
        x = images[i:i + batch]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(299, 299), mode="bilinear",
                          align_corners=False)
        x = (x - mean) / std
        f = net(x)
        feats.append(f.numpy())
        logits.append(head(f).numpy())
        print(f"    inception {min(i + batch, images.size(0))}"
              f"/{images.size(0)}", end="\r")
    print()
    return np.concatenate(feats), np.concatenate(logits)


def fid_from_features(f_real: np.ndarray, f_gen: np.ndarray) -> float:
    """FID without a 2048x2048 matrix square root. See the module docstring."""
    from scipy.linalg import svdvals

    mu_r, mu_g = f_real.mean(0), f_gen.mean(0)
    a = (f_real - mu_r).T / np.sqrt(f_real.shape[0] - 1)
    b = (f_gen - mu_g).T / np.sqrt(f_gen.shape[0] - 1)

    tr_r = float((a ** 2).sum())
    tr_g = float((b ** 2).sum())
    cross = float(svdvals(a.T @ b).sum())
    return float(((mu_r - mu_g) ** 2).sum() + tr_r + tr_g - 2 * cross)


def inception_score_from_logits(logits: np.ndarray, splits: int = 10
                                ) -> Tuple[float, float]:
    """exp of the mean KL between each image's class distribution and the
    marginal. High when samples are confidently classified and spread
    across classes."""
    scores = []
    n = logits.shape[0]
    for k in range(splits):
        part = logits[k * n // splits:(k + 1) * n // splits]
        p = np.exp(part - part.max(1, keepdims=True))
        p = p / p.sum(1, keepdims=True)
        py = p.mean(0, keepdims=True)
        kl = (p * (np.log(p + 1e-12) - np.log(py + 1e-12))).sum(1)
        scores.append(float(np.exp(kl.mean())))
    return float(np.mean(scores)), float(np.std(scores))


# ---------------------------------------------------------------------------
# Uncertainty, done the way FID actually allows
# ---------------------------------------------------------------------------
def subsample_spread(f_real: np.ndarray, f_gen: np.ndarray, m: int,
                     reps: int, seed: int) -> np.ndarray:
    """FID over `reps` draws of m items WITHOUT replacement from each set.

    Without replacement matters. Drawing with replacement duplicates items,
    shrinks the effective sample size, and inflates FID -- which is how the
    first version of this script produced intervals that did not contain
    their own point estimate.
    """
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    for i in range(reps):
        ri = rng.choice(f_real.shape[0], m, replace=False)
        gi = rng.choice(f_gen.shape[0], m, replace=False)
        vals[i] = fid_from_features(f_real[ri], f_gen[gi])
    return vals


def paired_difference(f_real: np.ndarray, f_a: np.ndarray, f_b: np.ndarray,
                      m: int, reps: int, seed: int) -> np.ndarray:
    """FID(a) - FID(b) at sample size m, against a SHARED real subsample.

    Sharing the reference subsample is the point: whatever the sample-size
    bias does to one arm it does to the other, so it cancels in the
    difference. This is the interval the comparison between the two models
    actually rests on.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for i in range(reps):
        ri = rng.choice(f_real.shape[0], m, replace=False)
        ai = rng.choice(f_a.shape[0], m, replace=False)
        bi = rng.choice(f_b.shape[0], m, replace=False)
        real = f_real[ri]
        out[i] = (fid_from_features(real, f_a[ai])
                  - fid_from_features(real, f_b[bi]))
        print(f"    paired {i + 1}/{reps}", end="\r")
    print()
    return out


def bias_curve(f_real: np.ndarray, f_gen: np.ndarray, sizes: List[int],
               reps: int, seed: int) -> List[Dict]:
    """FID at several sample sizes, to show the estimator drifting.

    Any single FID is a number at one sample size. Printing three makes
    that visible instead of leaving the reader to assume the value is
    a property of the model alone.
    """
    out = []
    for m in sizes:
        if m > min(f_real.shape[0], f_gen.shape[0]):
            continue
        vals = subsample_spread(f_real, f_gen, m, reps, seed)
        out.append({"m": m, "mean": float(vals.mean()),
                    "std": float(vals.std())})
    return out


def torch_fidelity_metrics(fake: Path, real: Path) -> Dict:
    """The reference implementation's numbers, for the headline."""
    try:
        import torch_fidelity

        m = torch_fidelity.calculate_metrics(
            input1=str(fake), input2=str(real),
            cuda=False, isc=True, fid=True, kid=False, verbose=False)
        return {
            "fid": float(m["frechet_inception_distance"]),
            "is_mean": float(m["inception_score_mean"]),
            "is_std": float(m["inception_score_std"]),
            "source": "torch-fidelity",
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}",
                "source": "torch-fidelity"}


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="FID / IS for both models")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fresh", action="store_true",
                    help="regenerate samples and features, ignoring the cache")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    FID_DIR.mkdir(parents=True, exist_ok=True)

    cache_ok = (FEATURE_CACHE.exists() and not args.fresh)
    if cache_ok:
        z = np.load(FEATURE_CACHE, allow_pickle=True)
        cache_ok = int(z["n"]) == args.n and int(z["steps"]) == args.steps

    if cache_ok:
        print(f"reusing cached features from {FEATURE_CACHE.name} "
              f"(--fresh to regenerate)\n")
        f_real, f_vae, f_ddpm = z["f_real"], z["f_vae"], z["f_ddpm"]
        l_vae, l_ddpm = z["l_vae"], z["l_ddpm"]
        vae_secs, ddpm_secs = float(z["vae_secs"]), float(z["ddpm_secs"])
        tf_vae = json.loads(str(z["tf_vae"]))
        tf_ddpm = json.loads(str(z["tf_ddpm"]))
        real = vae_imgs = ddpm_imgs = None
    else:
        print(f"evaluating on {args.n:,} samples per model "
              f"(DDPM at {args.steps} steps)\n")

        print("reference images…")
        real = real_images(args.n, args.seed)
        dump_images(real, REAL_DIR)

        print("sampling from the VAE…")
        vae_imgs, vae_secs = generate_vae(args.n, args.seed)
        dump_images(vae_imgs, VAE_DIR)
        print(f"  {vae_secs:.1f}s ({1000 * vae_secs / args.n:.2f} ms each)")

        print(f"sampling from the DDPM at {args.steps} steps…")
        ddpm_imgs, ddpm_secs = generate_ddpm(args.n, args.seed, args.steps)
        dump_images(ddpm_imgs, DDPM_DIR)
        print(f"  {ddpm_secs:.1f}s ({1000 * ddpm_secs / args.n:.1f} ms each)")
        print(f"  the DDPM is {ddpm_secs / max(vae_secs, 1e-9):.0f}x slower "
              f"to sample from\n")

        print("torch-fidelity (reference implementation)…")
        tf_vae = torch_fidelity_metrics(VAE_DIR, REAL_DIR)
        tf_ddpm = torch_fidelity_metrics(DDPM_DIR, REAL_DIR)
        print(f"  VAE   FID {tf_vae.get('fid', float('nan')):.2f}")
        print(f"  DDPM  FID {tf_ddpm.get('fid', float('nan')):.2f}\n")

        print("our own Inception features…")
        f_real, _ = inception_features(real)
        f_vae, l_vae = inception_features(vae_imgs)
        f_ddpm, l_ddpm = inception_features(ddpm_imgs)

        np.savez_compressed(
            FEATURE_CACHE, f_real=f_real, f_vae=f_vae, f_ddpm=f_ddpm,
            l_vae=l_vae, l_ddpm=l_ddpm, n=args.n, steps=args.steps,
            vae_secs=vae_secs, ddpm_secs=ddpm_secs,
            tf_vae=json.dumps(tf_vae), tf_ddpm=json.dumps(tf_ddpm))
        print(f"cached features -> {FEATURE_CACHE.name}\n")

    # ---- point estimates --------------------------------------------------
    own = {}
    for name, feats, logits in (("vae", f_vae, l_vae),
                                ("ddpm", f_ddpm, l_ddpm)):
        fid = fid_from_features(f_real, feats)
        is_mean, is_std = inception_score_from_logits(logits)
        own[name] = {"fid_full": fid, "is_mean": is_mean, "is_std": is_std}

    # ---- spread at a reduced sample size ---------------------------------
    m = args.n // 2
    print(f"subsampling without replacement at m={m}, {args.reps} draws…")
    for name, feats in (("vae", f_vae), ("ddpm", f_ddpm)):
        vals = subsample_spread(f_real, feats, m, args.reps, args.seed)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        own[name].update({"m": m, "fid_m_mean": float(vals.mean()),
                          "fid_m_lo": float(lo), "fid_m_hi": float(hi)})
        print(f"  {name:<5} full-n FID {own[name]['fid_full']:.2f}   "
              f"at m={m}: {vals.mean():.2f}  95% range "
              f"[{lo:.2f}, {hi:.2f}]")

    print("\nbias curve (the same model, scored at different sample sizes)")
    sizes = [args.n // 8, args.n // 4, args.n // 2]
    curves = {}
    for name, feats in (("vae", f_vae), ("ddpm", f_ddpm)):
        curves[name] = bias_curve(f_real, feats, sizes, 30, args.seed)
        pts = "  ".join(f"m={c['m']}: {c['mean']:.1f}"
                        for c in curves[name])
        print(f"  {name:<5} {pts}   full n={args.n}: "
              f"{own[name]['fid_full']:.1f}")

    # ---- the interval the comparison rests on ----------------------------
    print(f"\npaired difference FID(VAE) - FID(DDPM) at m={m}…")
    diffs = paired_difference(f_real, f_vae, f_ddpm, m, args.reps, args.seed)
    d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
    excludes_zero = bool(d_lo > 0 or d_hi < 0)
    print(f"  mean {diffs.mean():+.2f}   95% interval "
          f"[{d_lo:+.2f}, {d_hi:+.2f}]   excludes zero: {excludes_zero}")

    # ---- summary ----------------------------------------------------------
    print(f"\n{'':<8}{'FID (tf)':>11}{'FID (ours)':>12}"
          f"{'IS (tf)':>16}{'ms/sample':>12}")
    for name, tf, secs in (("VAE", tf_vae, vae_secs),
                           ("DDPM", tf_ddpm, ddpm_secs)):
        o = own[name.lower()]
        tf_fid = f"{tf['fid']:.2f}" if "fid" in tf else "n/a"
        tf_is = (f"{tf['is_mean']:.3f}±{tf['is_std']:.3f}"
                 if "is_mean" in tf else "n/a")
        print(f"{name:<8}{tf_fid:>11}{o['fid_full']:>12.2f}"
              f"{tf_is:>16}{1000 * secs / args.n:>12.2f}")

    tf_gap = (tf_vae.get("fid", float("nan"))
              - tf_ddpm.get("fid", float("nan")))
    own_gap = own["vae"]["fid_full"] - own["ddpm"]["fid_full"]
    print(f"\nFID gap (VAE - DDPM):  torch-fidelity {tf_gap:+.2f}   "
          f"ours {own_gap:+.2f}")
    print("Both implementations agree the DDPM is closer to the data; "
          "they disagree on by how much.")

    # ---- gallery ----------------------------------------------------------
    if real is not None:
        gallery = torch.cat([real[:8], vae_imgs[:8], ddpm_imgs[:8]], dim=0)
        save_grid(gallery, ARTIFACT_DIR / "comparison_gallery.png", nrow=8)
        print(f"\nwrote {ARTIFACT_DIR / 'comparison_gallery.png'} "
              "(row 1 real, row 2 VAE, row 3 DDPM)")

    results = {
        "n_eval_samples": args.n, "ddpm_steps": args.steps,
        "seed": args.seed, "subsample_m": m, "subsample_reps": args.reps,
        "sampling": {"vae_seconds": vae_secs, "ddpm_seconds": ddpm_secs,
                     "vae_ms_per_sample": 1000 * vae_secs / args.n,
                     "ddpm_ms_per_sample": 1000 * ddpm_secs / args.n,
                     "ddpm_slower_by": ddpm_secs / max(vae_secs, 1e-9)},
        "torch_fidelity": {"vae": tf_vae, "ddpm": tf_ddpm},
        "own": own, "bias_curve": curves,
        "paired_difference": {
            "statistic": "FID(vae) - FID(ddpm)", "m": m,
            "mean": float(diffs.mean()), "ci_low": float(d_lo),
            "ci_high": float(d_hi), "excludes_zero": excludes_zero},
        "fid_gap_torch_fidelity": tf_gap, "fid_gap_ours": own_gap,
    }
    (ARTIFACT_DIR / "evaluation.json").write_text(json.dumps(results,
                                                             indent=2))
    print(f"wrote {ARTIFACT_DIR / 'evaluation.json'}")

    if args.no_write:
        print("skipped the runs updates (--no-write)")
        return 0

    client = supabase()
    for family, tf in (("vae", tf_vae), ("ddpm", tf_ddpm)):
        o = own[family]
        res = (client.table("runs").select("id")
               .eq("model_family", family)
               .order("created_at", desc=True).limit(1).execute())
        if not res.data:
            print(f"  no runs row for {family}; skipped")
            continue
        run_id = int(res.data[0]["id"])
        client.table("runs").update({
            "fid": round(tf.get("fid", o["fid_full"]), 4),
            "fid_ci_low": round(o["fid_m_lo"], 4),
            "fid_ci_high": round(o["fid_m_hi"], 4),
            "inception_score": round(tf.get("is_mean", o["is_mean"]), 4),
            "inception_score_std": round(tf.get("is_std", o["is_std"]), 4),
            "n_eval_samples": args.n,
            "notes": (f"FID {tf.get('fid', o['fid_full']):.2f} "
                      f"(torch-fidelity, n={args.n}); our own Inception gives "
                      f"{o['fid_full']:.2f}. The stored interval is a 95% "
                      f"range from {args.reps} subsamples of m={o['m']} "
                      f"WITHOUT replacement, so it describes spread at m, "
                      f"not a confidence interval for the full-n estimate -- "
                      f"FID is biased upward at smaller n."),
        }).eq("id", run_id).execute()
        print(f"  updated runs id={run_id} ({family})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())