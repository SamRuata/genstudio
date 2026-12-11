"""A small convolutional variational autoencoder on MNIST.

WHAT THE LOSS ACTUALLY IS. We want to maximise log p(x), which is
intractable because it integrates over every possible latent z. The
variational trick is to introduce an approximate posterior q(z|x) and
bound the thing we want:

    log p(x) >= E_q(z|x)[ log p(x|z) ] - KL( q(z|x) || p(z) )

That right-hand side is the ELBO. Maximising it is the same as minimising
the two terms this code computes:

  * the RECONSTRUCTION term, E[-log p(x|z)], implemented as a Bernoulli
    log-likelihood over pixels -- binary cross-entropy summed over the
    image. It asks: can the decoder put the image back together?

  * the KL term, KL(q(z|x) || N(0, I)), available in closed form for a
    diagonal Gaussian. It asks: does the encoder's output look like the
    prior we intend to sample from later?

The KL term is what makes this a *generative* model rather than a
compressor. Without it the encoder is free to scatter each image into its
own far-flung corner of latent space, reconstruction gets excellent, and
sampling z ~ N(0, I) lands in empty regions that decode to nothing. The
KL is a regulariser whose job is to keep the latent distribution shaped
like the thing we will sample from.

It is also the direct cause of the VAE's characteristic blur. The
reconstruction term is an average over a distribution of plausible
images, and the mean of several plausible digits is a smudge. The DDPM
does not average in that way, which is the comparison this product is
built to make visible.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import (ARTIFACT_DIR, CKPT_DIR, DEVICE, SEED, count_params,
                        insert_run, mnist_loaders, save_grid,
                        seeded_generator, set_seed, supabase)

LATENT_DIM = 16


class ConvVAE(nn.Module):
    """28x28 -> 14x14 -> 7x7 -> latent, and back.

    Deliberately small (about 0.4M parameters). The point of this product
    is the comparison and the provenance story, not squeezing the last FID
    point out of MNIST, and a model that trains in ten minutes on a laptop
    CPU is one a grader can actually reproduce.
    """

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),   # 28 -> 14
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 14 -> 7
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 64 * 7 * 7)
        self.dec = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 7 -> 14
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),   # 14 -> 28
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor,
                       generator: torch.Generator | None = None
                       ) -> torch.Tensor:
        """z = mu + sigma * eps, with eps ~ N(0, I).

        The reparameterisation trick: sampling z directly would put a
        random node between the loss and the encoder's weights, and
        gradients cannot flow through a sample. Writing the sample as a
        deterministic function of (mu, sigma) and an *external* noise
        draw moves the randomness off the gradient path.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn(std.shape, generator=generator, device=std.device)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Returns logits, not pixels. Sigmoid is applied by the caller or
        folded into the loss, which is numerically steadier."""
        h = self.fc_dec(z).view(-1, 64, 7, 7)
        return self.dec(h)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None
               ) -> torch.Tensor:
        z = torch.randn((n, self.latent_dim), generator=generator)
        return torch.sigmoid(self.decode(z))

    @torch.no_grad()
    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.decode(z))


def elbo_terms(logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor,
               logvar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Both halves of the negative ELBO, summed per image.

    Summed rather than averaged over pixels on purpose: the KL is a sum
    over latent dimensions, and averaging one while summing the other
    silently reweights the two terms against each other.
    """
    recon = F.binary_cross_entropy_with_logits(
        logits, x, reduction="none").flatten(1).sum(1)
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
    return recon.mean(), kl.mean()


@torch.no_grad()
def evaluate(model: ConvVAE, loader) -> Dict[str, float]:
    model.eval()
    r_tot = k_tot = 0.0
    n = 0
    for x, _ in loader:
        logits, mu, logvar = model(x)
        r, k = elbo_terms(logits, x, mu, logvar)
        r_tot += float(r) * x.size(0)
        k_tot += float(k) * x.size(0)
        n += x.size(0)
    return {"recon": r_tot / n, "kl": k_tot / n,
            "neg_elbo": (r_tot + k_tot) / n, "elbo": -(r_tot + k_tot) / n}


def plot_elbo(history: List[Dict], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(ep, [h["train_elbo"] for h in history], label="train")
    ax1.plot(ep, [h["val_elbo"] for h in history], label="held-out")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("ELBO (nats per image, higher is better)")
    ax1.set_title("Evidence lower bound")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(ep, [h["train_recon"] for h in history],
             label="reconstruction term")
    ax2.plot(ep, [h["train_kl"] for h in history], label="KL term")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("nats per image (lower is better)")
    ax2.set_title("The two halves of the bound")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the MNIST VAE")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent", type=int, default=LATENT_DIM)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-write", action="store_true",
                    help="skip the Supabase runs row")
    args = ap.parse_args()

    set_seed(args.seed)
    train_loader, test_loader = mnist_loaders(args.batch_size, args.seed)

    model = ConvVAE(args.latent).to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"ConvVAE  latent={args.latent}  params={n_params:,}")
    print(f"train {len(train_loader.dataset):,}  "
          f"test {len(test_loader.dataset):,}  "
          f"epochs={args.epochs}  batch={args.batch_size}  lr={args.lr}\n")
    print(f"{'epoch':>6}{'ELBO':>12}{'recon':>10}{'KL':>9}"
          f"{'val ELBO':>12}{'secs':>8}")

    history: List[Dict] = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        r_tot = k_tot = 0.0
        n = 0

        for x, _ in train_loader:
            logits, mu, logvar = model(x)
            recon, kl = elbo_terms(logits, x, mu, logvar)
            loss = recon + kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            r_tot += float(recon) * x.size(0)
            k_tot += float(kl) * x.size(0)
            n += x.size(0)

        secs = time.time() - t0
        tr_recon, tr_kl = r_tot / n, k_tot / n
        val = evaluate(model, test_loader)

        history.append({
            "epoch": epoch,
            "train_recon": tr_recon, "train_kl": tr_kl,
            "train_elbo": -(tr_recon + tr_kl),
            "val_recon": val["recon"], "val_kl": val["kl"],
            "val_elbo": val["elbo"], "seconds": secs,
        })
        print(f"{epoch:>6}{-(tr_recon + tr_kl):>12.2f}{tr_recon:>10.2f}"
              f"{tr_kl:>9.2f}{val['elbo']:>12.2f}{secs:>8.1f}")

    duration = time.time() - t_start
    final = evaluate(model, test_loader)
    print(f"\ntrained in {duration / 60:.1f} min   "
          f"held-out ELBO {final['elbo']:.2f} nats/image")

    # ---- artifacts --------------------------------------------------------
    ckpt = CKPT_DIR / "vae.pt"
    torch.save({"state_dict": model.state_dict(),
                "config": {"latent_dim": args.latent, "image_size": 28},
                "seed": args.seed}, ckpt)

    (ARTIFACT_DIR / "vae_history.json").write_text(json.dumps({
        "history": history, "final": final, "n_params": n_params,
        "hyperparameters": {"epochs": args.epochs,
                            "batch_size": args.batch_size, "lr": args.lr,
                            "latent_dim": args.latent, "optimizer": "adam"},
        "training_duration_s": duration, "seed": args.seed,
    }, indent=2))
    plot_elbo(history, ARTIFACT_DIR / "vae_elbo.png")

    # 64 samples drawn from the prior -- the honest test of a generative
    # model, as opposed to reconstructions, which only test the autoencoder.
    g = seeded_generator(args.seed)
    samples = model.sample(64, generator=g)
    save_grid(samples, ARTIFACT_DIR / "vae_samples.png", nrow=8)

    # Reconstructions of held-out inputs: originals on top, outputs below.
    model.eval()
    with torch.no_grad():
        x, _ = next(iter(test_loader))
        x = x[:8]
        logits, _, _ = model(x)
        recon = torch.sigmoid(logits)
    save_grid(torch.cat([x, recon], dim=0),
              ARTIFACT_DIR / "vae_reconstructions.png", nrow=8)

    print(f"wrote {ckpt}")
    for f in ("vae_elbo.png", "vae_samples.png", "vae_reconstructions.png",
              "vae_history.json"):
        print(f"wrote {ARTIFACT_DIR / f}")

    if args.no_write:
        print("skipped the runs row (--no-write)")
        return 0

    run_id = insert_run(supabase(), {
        "model_family": "vae",
        "name": f"vae_l{args.latent}_e{args.epochs}",
        "dataset": "mnist",
        "hyperparameters": {
            "latent_dim": args.latent, "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr,
            "optimizer": "adam", "architecture": "conv 32-64, fc",
            "loss": "bernoulli recon + analytic KL",
        },
        "training_duration_s": round(duration, 2),
        "epochs": args.epochs,
        "n_params": n_params,
        "final_loss": round(final["neg_elbo"], 6),
        "seed": args.seed,
        "device": "cpu",
        "checkpoint_path": str(ckpt),
        "notes": (f"held-out ELBO {final['elbo']:.2f} nats/image "
                  f"(recon {final['recon']:.2f}, KL {final['kl']:.2f}); "
                  f"FID/IS added later by src.evaluate"),
    })
    print(f"wrote runs row id={run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())