"""A small denoising diffusion probabilistic model on MNIST.

THE FORWARD PROCESS is fixed and has no parameters. It takes a real image
and destroys it over T steps by adding Gaussian noise:

    q(x_t | x_{t-1}) = N( sqrt(1 - beta_t) x_{t-1},  beta_t I )

Because each step is Gaussian, the composition has a closed form, and we
can jump straight to any timestep without simulating the ones before it:

    q(x_t | x_0) = N( sqrt(a_bar_t) x_0,  (1 - a_bar_t) I )
    equivalently   x_t = sqrt(a_bar_t) x_0 + sqrt(1 - a_bar_t) eps

That closed form is the whole reason training is cheap: we sample a
random t, jump there in one line, and never unroll a chain.

THE REVERSE PROCESS is what we learn. Undoing one noising step exactly is
intractable, but for small beta it is well approximated by a Gaussian
whose mean we can parameterise. The useful algebra is that predicting the
mean is equivalent to predicting the noise that was added -- so the
network takes (x_t, t) and outputs an estimate of eps.

WHICH IS WHY THE LOSS IS A PLAIN MSE:

    L = E_{x0, t, eps} || eps - eps_theta(x_t, t) ||^2

The full variational bound for a diffusion model is a sum of KL terms
between Gaussians, one per timestep. Written out and reweighted, it
collapses to exactly this -- a weighted noise-prediction MSE. Dropping
the weights (the "simple" objective of Ho et al.) works better in
practice and is what this file implements. Intuitively the network is
doing one job at every noise level: look at a corrupted image and say
which part of it is the corruption.

WHY THE SAMPLES ARE SHARPER THAN THE VAE'S. A VAE must commit to one
output in a single decoder pass, and the expectation of several plausible
digits is a blur. A diffusion model takes many small steps, and each step
only has to make the image slightly less noisy -- an easier question,
asked repeatedly, that never requires averaging over alternatives.

The price is sampling cost: one forward pass for the VAE, one per
denoising step here. That trade is the comparison this product exists to
show, and both halves of it are measured.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import (ARTIFACT_DIR, CKPT_DIR, DEVICE, SEED, count_params,
                        insert_run, mnist_loaders, save_grid,
                        seeded_generator, set_seed, supabase)

TIMESTEPS = 400


# ---------------------------------------------------------------------------
# Noise schedule
# ---------------------------------------------------------------------------
def cosine_alpha_bars(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule (Nichol & Dhariwal).

    Preferred over the original linear schedule at this resolution: a
    linear schedule destroys a 28x28 image almost completely in its first
    quarter, so most of the training budget is spent on timesteps where
    the input is already pure noise and there is nothing to learn.
    """
    t = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-8, 1.0)


class Diffusion:
    """Buffers for the forward process, and the samplers.

    Sampling is DDIM-style with timestep respacing, which gives two
    things this product needs. A caller can ask for any number of
    denoising steps -- 10, 50, 400 -- without retraining, which is the
    slider in the UI and the quality-versus-speed trade in the report.
    And at eta = 0 the sampler is fully deterministic, so a seed plus a
    step count reproduces an image exactly. That is what lets a
    provenance manifest claim reproducibility and mean it.
    """

    def __init__(self, timesteps: int = TIMESTEPS) -> None:
        self.T = timesteps
        ab = cosine_alpha_bars(timesteps).float()
        self.alpha_bars = ab[1:]              # a_bar_t for t = 0..T-1
        self.alpha_bars_prev = ab[:-1]

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:
        """Jump to timestep t in one step, using the closed form."""
        ab = self.alpha_bars[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def p_losses(self, model: nn.Module, x0: torch.Tensor,
                 t: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        return F.mse_loss(model(x_t, t), noise)

    @torch.no_grad()
    def sample(self, model: nn.Module, n: int, steps: int = 50,
               generator: Optional[torch.Generator] = None,
               eta: float = 0.0, capture_every: int = 0,
               x_T: Optional[torch.Tensor] = None
               ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Generate n images in `steps` denoising steps.

        Returns (images in [0, 1], trajectory). The trajectory holds the
        model's current best guess at the clean image at every
        capture_every-th step -- not the noisy x_t, because showing x_t
        mostly shows noise. Watching x0-hat resolve is what makes the
        reverse process legible to a non-expert.
        """
        model.eval()
        steps = max(1, min(steps, self.T))

        # Evenly spaced subsequence of the training timesteps, descending.
        idx = torch.linspace(0, self.T - 1, steps).round().long().flip(0)

        x = (torch.randn((n, 1, 28, 28), generator=generator)
             if x_T is None else x_T.clone())

        traj: List[torch.Tensor] = []
        for i, t_cur in enumerate(idx):
            t_batch = torch.full((n,), int(t_cur), dtype=torch.long)
            eps = model(x, t_batch)

            ab_t = self.alpha_bars[t_cur]
            ab_prev = (self.alpha_bars[idx[i + 1]] if i + 1 < len(idx)
                       else torch.tensor(1.0))

            # The model predicts the noise; invert the forward closed form
            # to recover its implied clean image.
            x0_hat = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)

            # eta controls how stochastic the reverse step is. eta = 0 is
            # DDIM: deterministic given x_T, which is what makes a seed a
            # real reproduction instruction rather than a hint.
            sigma = (eta * ((1 - ab_prev) / (1 - ab_t)).sqrt()
                     * (1 - ab_t / ab_prev).sqrt()) if eta > 0 else 0.0
            dir_xt = (1 - ab_prev - (sigma ** 2 if eta > 0 else 0.0)
                      ).clamp(min=0).sqrt() * eps
            x = ab_prev.sqrt() * x0_hat + dir_xt
            if eta > 0:
                x = x + sigma * torch.randn(x.shape, generator=generator)

            if capture_every and (i % capture_every == 0
                                  or i == len(idx) - 1):
                traj.append(((x0_hat + 1) / 2).clamp(0, 1).clone())

        return ((x + 1) / 2).clamp(0, 1), traj


# ---------------------------------------------------------------------------
# The network: a small time-conditioned UNet
# ---------------------------------------------------------------------------
class TimeEmbedding(nn.Module):
    """Sinusoidal features of t, then a small MLP.

    The same network handles every noise level, so it must be told which
    one it is looking at. Sinusoidal features give nearby timesteps
    similar representations, which is the right inductive bias when the
    task changes smoothly with t.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(),
                                 nn.Linear(dim * 4, dim * 4))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.mlp(emb)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, temb: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(temb, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = (nn.Conv2d(cin, cout, 1) if cin != cout
                     else nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(t))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """28 -> 14 -> 7 -> 14 -> 28, with skip connections.

    No attention layers. They are standard in diffusion UNets and they
    are also the most expensive part; MNIST digits have no long-range
    structure worth the cost, and leaving them out is what makes this
    trainable on a laptop CPU in under an hour.
    """

    def __init__(self, base: int = 64) -> None:
        super().__init__()
        temb_dim = base * 4
        self.time = TimeEmbedding(base)

        self.in_conv = nn.Conv2d(1, base, 3, padding=1)
        self.d1 = ResBlock(base, base, temb_dim)
        self.down1 = nn.Conv2d(base, base, 3, stride=2, padding=1)    # 28->14
        self.d2 = ResBlock(base, base * 2, temb_dim)
        self.down2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)
        self.mid = ResBlock(base * 2, base * 2, temb_dim)             # 7

        self.u2 = ResBlock(base * 4, base, temb_dim)
        self.u1 = ResBlock(base * 2, base, temb_dim)
        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time(t)

        h0 = self.in_conv(x)
        h1 = self.d1(h0, temb)              # 28
        h2 = self.d2(self.down1(h1), temb)  # 14
        m = self.mid(self.down2(h2), temb)  # 7

        u = F.interpolate(m, scale_factor=2, mode="nearest")        # 14
        u = self.u2(torch.cat([u, h2], dim=1), temb)
        u = F.interpolate(u, scale_factor=2, mode="nearest")        # 28
        u = self.u1(torch.cat([u, h1], dim=1), temb)
        return self.out_conv(F.silu(self.out_norm(u)))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Train the MNIST DDPM")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--timesteps", type=int, default=TIMESTEPS)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    train_loader, _ = mnist_loaders(args.batch_size, args.seed)

    model = UNet(args.base).to(DEVICE)
    diff = Diffusion(args.timesteps)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    steps_per_epoch = len(train_loader)
    print(f"UNet base={args.base}  params={n_params:,}  "
          f"T={args.timesteps}  cosine schedule")
    print(f"train {len(train_loader.dataset):,}  epochs={args.epochs}  "
          f"batch={args.batch_size}  lr={args.lr}")
    print(f"{steps_per_epoch} steps/epoch, "
          f"{steps_per_epoch * args.epochs:,} total\n")
    print(f"{'epoch':>6}{'MSE loss':>12}{'secs':>8}{'eta (min)':>12}")

    history: List[Dict] = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total = 0.0
        n = 0

        for x, _ in train_loader:
            x = x * 2.0 - 1.0          # the schedule assumes [-1, 1]
            t = torch.randint(0, diff.T, (x.size(0),), dtype=torch.long)
            loss = diff.p_losses(model, x, t)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total += float(loss) * x.size(0)
            n += x.size(0)

        secs = time.time() - t0
        remaining = (args.epochs - epoch) * secs / 60
        history.append({"epoch": epoch, "loss": total / n, "seconds": secs})
        print(f"{epoch:>6}{total / n:>12.5f}{secs:>8.1f}{remaining:>12.1f}")

    duration = time.time() - t_start
    print(f"\ntrained in {duration / 60:.1f} min   "
          f"final MSE {history[-1]['loss']:.5f}")

    # ---- artifacts --------------------------------------------------------
    ckpt = CKPT_DIR / "ddpm.pt"
    torch.save({"state_dict": model.state_dict(),
                "config": {"base": args.base, "timesteps": args.timesteps,
                           "image_size": 28, "schedule": "cosine"},
                "seed": args.seed}, ckpt)

    print(f"\nsampling 64 images in {args.sample_steps} steps…")
    t0 = time.time()
    g = seeded_generator(args.seed)
    samples, _ = diff.sample(model, 64, steps=args.sample_steps, generator=g)
    sample_secs = time.time() - t0
    save_grid(samples, ARTIFACT_DIR / "ddpm_samples.png", nrow=8)
    print(f"  {sample_secs:.1f}s for 64 images "
          f"({1000 * sample_secs / 64:.0f} ms each)")

    # The denoising trajectory for a single image: the reverse process
    # made visible, which is the thing a non-expert actually needs to see.
    print("capturing a denoising trajectory…")
    g = seeded_generator(args.seed + 1)
    _, traj = diff.sample(model, 1, steps=args.sample_steps, generator=g,
                          capture_every=max(1, args.sample_steps // 9))
    save_grid(torch.cat(traj, dim=0),
              ARTIFACT_DIR / "ddpm_trajectory.png", nrow=len(traj))

    (ARTIFACT_DIR / "ddpm_history.json").write_text(json.dumps({
        "history": history, "n_params": n_params,
        "hyperparameters": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "lr": args.lr, "base_channels": args.base,
            "timesteps": args.timesteps, "schedule": "cosine",
            "objective": "epsilon-prediction MSE", "optimizer": "adam",
            "grad_clip": 1.0, "sampler": "ddim", "eta": 0.0,
        },
        "training_duration_s": duration,
        "sample_seconds_64": sample_secs,
        "sample_steps": args.sample_steps, "seed": args.seed,
    }, indent=2))

    print(f"wrote {ckpt}")
    for f in ("ddpm_samples.png", "ddpm_trajectory.png",
              "ddpm_history.json"):
        print(f"wrote {ARTIFACT_DIR / f}")

    if args.no_write:
        print("skipped the runs row (--no-write)")
        return 0

    run_id = insert_run(supabase(), {
        "model_family": "ddpm",
        "name": f"ddpm_b{args.base}_T{args.timesteps}_e{args.epochs}",
        "dataset": "mnist",
        "hyperparameters": {
            "base_channels": args.base, "timesteps": args.timesteps,
            "schedule": "cosine", "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr,
            "optimizer": "adam", "grad_clip": 1.0,
            "objective": "epsilon-prediction MSE",
            "sampler": "ddim (eta=0, deterministic)",
            "default_sample_steps": args.sample_steps,
        },
        "training_duration_s": round(duration, 2),
        "epochs": args.epochs,
        "n_params": n_params,
        "final_loss": round(history[-1]["loss"], 6),
        "seed": args.seed,
        "device": "cpu",
        "checkpoint_path": str(ckpt),
        "notes": (f"{1000 * sample_secs / 64:.0f} ms per image at "
                  f"{args.sample_steps} steps; deterministic at eta=0 so a "
                  f"seed plus a step count reproduces a sample exactly; "
                  f"FID/IS added later by src.evaluate"),
    })
    print(f"wrote runs row id={run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())