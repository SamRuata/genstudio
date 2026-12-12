# GenStudio

**CST-435 — Product 7**
A variational autoencoder and a diffusion model, trained on the same data, compared honestly — and a signed receipt for every image either of them makes.

---

## Deliverables

| | |
|---|---|
| **GitHub** | https://github.com/SamRuata/genstudio |
| **Streamlit Cloud** | https://genstudio-lbeg38pcsvvghkzvz5jwgf.streamlit.app/ |
| **Render (API)** | https://genstudio.onrender.com — interactive docs at [`/docs`](https://genstudio.onrender.com/docs) |
| **Supabase project reference** | `jtffvksyysdirtjzvfaa` |
| **Product presentation (video)** | *[PASTE VIDEO LINK HERE]* |
| **Engineering report** | [below, in this README](#engineering-report) |

---

## The pitch

A science-communication team wants a demo that lets non-experts compare two ways of generating an image and walk away understanding both the trade-off and the risk. The lab will not publish it without a real provenance story attached.

GenStudio is that demo. A VAE and a DDPM, both trained on **MNIST**, both reachable from a browser, side by side. Every image either model produces is hashed, logged, and accompanied by a **C2PA-style manifest signed with Ed25519** — which anyone holding the published public key can verify without asking us for anything.

**Why MNIST.** Fashion-MNIST costs the same and teaches less; CelebA at 64×64 is roughly twenty times the compute and there is no GPU here. MNIST lets both models train to convergence on a laptop CPU, which means the entire comparison is reproducible by whoever reads this. It also makes the evaluation section more interesting rather than less: FID and Inception Score both run ImageNet-trained features over grayscale digits, and watching two implementations of the same metric disagree by a factor of 2.6 is a better lesson than a number that merely looks authoritative.

The honest headline: **the diffusion model makes better images and the autoencoder makes them 1,676× faster**, and the provenance manifest proves considerably less than the phrase "signed provenance" suggests.

---

## Architecture

```
┌──────────────────────────┐        ┌──────────────────────────────┐
│  Streamlit Cloud         │        │  Render.com                  │
│  7 tabs                  │ HTTPS  │  FastAPI, 0.1 CPU / 512 MB   │
│  Concepts · VAE · DDPM   │───────▶│                              │
│  Reconstruct · Evaluation│◀───────│  VAE   220,385 params        │
│  Sample Audit            │  JSON  │  DDPM  1,304,257 params      │
│  Provenance & Model Card │        │  Ed25519 signing             │
└───────────┬──────────────┘        └───────────────┬──────────────┘
            │                                       │
            │ anon key, SELECT only                 │ service_role
            │                                       │ INSERT
            ▼                                       ▼
   ┌──────────────────────────────────────────────────────────┐
   │  Supabase Postgres                                       │
   │                                                          │
   │  runs                 model_family, hyperparameters,     │
   │                       FID, IS, training_duration         │
   │  samples              run_id, sample_hash, seed,         │
   │                       denoising_steps / latent_summary,  │
   │                       thumbnail (≤4 KB, CHECK-enforced)  │
   │  provenance_manifests sample_id, signed_manifest_json,   │
   │                       signature, signature_alg           │
   │                                                          │
   │  RLS on all three · anon may read, never write           │
   └──────────────────────────────────────────────────────────┘

   Offline, on a machine with memory and time:
   src/vae.py · src/ddpm.py · src/evaluate.py · src/keys.py
```

**Why this separation matters for a generative product specifically.** The training tier cannot run where the serving tier runs: the DDPM took 185 minutes of CPU. The evaluation tier cannot either — FID needs Inception and 3,000 images at 299×299. So the expensive, occasional work writes its results to `runs`, and the cheap, frequent work reads them. And the audit trail is readable with a key that can only read, which is what turns "we logged it" into something a stranger can check.

Unlike the previous products in this course, memory was never the constraint. Both checkpoints together are **6 MB** and are committed to the repository, so Render clones the weights with the code — no model registry, no quantization, no swapping. The constraint here was time per sample, and the Evaluation tab puts a number on it.

---

## The two models

### Variational autoencoder — where the ELBO comes from

We want to maximise `log p(x)`, which is intractable because it integrates over every latent that might have produced `x`. Introduce an approximate posterior `q(z|x)`, apply Jensen's inequality, and what falls out is a bound:

```
log p(x)  ≥  E_q(z|x)[ log p(x|z) ]  −  KL( q(z|x) ‖ p(z) )  =  ELBO
```

The first term is reconstruction, implemented as a Bernoulli log-likelihood over pixels. The second has a closed form for a diagonal Gaussian against `N(0, I)`:

```
KL = −½ Σ_j ( 1 + log σ²_j − µ²_j − σ²_j )
```

**The KL term is what makes this generative rather than a compressor.** Without it the encoder could scatter each image into its own distant corner of latent space; reconstruction would be superb and sampling `z ~ N(0, I)` would land in empty regions that decode to nothing. The KL pulls the posterior toward the distribution we intend to sample from — which is why the interpolation tab produces digits the whole way between two codes, and not noise in the middle.

Its failure mode is **posterior collapse**: if the KL falls toward zero the model is ignoring its latent entirely. We watched for it. The KL settled at **24.35 nats** and stayed there, so it did not happen.

**Architecture.** Conv 32→64, flatten, 16-dimensional latent, transposed-conv decoder. 220,385 parameters, 20 epochs, Adam at 1e-3, batch 128, seed 42. **10.2 minutes.** Held-out ELBO **−99.67 nats/image** (reconstruction 75.29, KL 24.35).

### Diffusion — forward, reverse, and why the loss is a plain MSE

The **forward** process has no parameters. It adds Gaussian noise `T` times until nothing is left:

```
q(x_t | x_{t−1}) = N( √(1−β_t) · x_{t−1},  β_t · I )
```

Because every step is Gaussian, the chain composes into one closed form, and we can jump to any noise level in a single line:

```
x_t = √ᾱ_t · x_0  +  √(1−ᾱ_t) · ε ,      ᾱ_t = Π (1−β_s)
```

That closed form is the entire reason training is affordable: sample a random `t`, jump there, never unroll a chain.

The **reverse** process is what we learn. Undoing one noising step exactly is intractable, but for small β it is closely Gaussian, and the algebra works out so that predicting the mean is equivalent to predicting the noise that was added. So:

```
L_simple = E_{x₀,t,ε} ‖ ε − ε_θ(x_t, t) ‖²
```

**Why that MSE is the right loss and not a shortcut.** The full variational bound for a diffusion model is a sum of KL divergences between Gaussians, one per timestep — the same ELBO logic as the VAE, applied `T` times. Written out and reweighted, it collapses to exactly this noise-prediction MSE. Dropping the weights (the "simple" objective) works better in practice. What remains is one job at every noise level: look at a corrupted image and say which part is the corruption.

**Architecture.** UNet 28→14→7→14→28 with residual blocks and sinusoidal timestep embeddings, no attention — MNIST has no long-range structure worth the cost, and omitting it is what made this trainable on a CPU. 1,304,257 parameters, T=400 on a **cosine** schedule (a linear schedule destroys a 28×28 image in its first quarter and wastes most of the budget on timesteps where there is nothing left to learn). 20 epochs, Adam at 2e-4, gradient clipping at 1.0, seed 42. **185.1 minutes.** Final MSE **0.03907**, down from 0.08967 after epoch one.

**Sampling** is DDIM with timestep respacing at **eta = 0**, which makes it deterministic. The caller can ask for any number of steps without retraining, and the pair (seed, steps) is a complete reproduction instruction — which is the only reason a provenance manifest can honestly claim reproducibility.

---

## Evaluation

**Method.** 1,000 samples per model against 1,000 held-out MNIST test images — test split, not train, so memorisation is not rewarded. FID and IS computed with **torch-fidelity**, the reference implementation. A second implementation using torchvision's Inception extracts features once so that resampling is affordable.

| | FID (torch-fidelity) | FID (ours) | Inception Score | ms per sample |
|---|---|---|---|---|
| **VAE** | 39.06 | 49.85 | 1.987 ± 0.075 | **0.09** |
| **DDPM** | **30.67** | **27.64** | 2.054 ± 0.126 | 144.12 |

**Paired difference, FID(VAE) − FID(DDPM) at m=500, against a shared reference subsample: +22.00, 95% interval [+19.21, +24.75], excluding zero.**

### Three things these numbers cannot do

**FID is a function of your sample size.** Same models, same checkpoints, scored at different `n`:

| samples | VAE | DDPM |
|---|---|---|
| 125 | 82.9 | 62.5 |
| 250 | 68.7 | 47.7 |
| 500 | 57.8 | 36.0 |
| 1000 | 49.9 | 27.6 |

Monotone in both. A 2,048-dimensional covariance estimated from a few hundred points is estimated badly, and FID rises accordingly. This is also why the interval above comes from **subsampling without replacement** rather than a bootstrap: a first version resampled *with* replacement, which duplicates items, shrinks the effective sample, and produced 95% intervals sitting entirely **above** their own point estimates. That was an artefact of the resampling scheme, not a property of the models, and the bias curve is what diagnosed it.

**Two implementations of the same metric disagree by a factor of 2.6.**

| implementation | VAE | DDPM | gap |
|---|---|---|---|
| torch-fidelity (reference) | 39.06 | 30.67 | **+8.39** |
| ours (torchvision Inception) | 49.85 | 27.64 | **+22.22** |

Same images, same models, different Inception weights and different preprocessing. They agree on which model is better and disagree substantially on by how much.

**Inception Score barely separates them at all** — 1.987 ± 0.075 against 2.054 ± 0.126, overlapping within one standard deviation, while FID separates them cleanly. IS asks whether a classifier assigns an image confidently to one of 1,000 ImageNet classes and whether predictions spread across classes. No ImageNet class is a handwritten digit. The class distribution is diffuse for both models, and the metric has almost nothing to work with.

### Qualitative

`artifacts/comparison_gallery.png` — real MNIST on top, VAE in the middle, diffusion on the bottom. The VAE's digits are recognisable and soft-edged. The diffusion samples have harder strokes and more variety, and also more outright failures: shapes that are not digits at all. FID rewards that trade. A human reader asked "which of these is a digit" might not.

---

## Dataset card

**MNIST**, 70,000 grayscale 28×28 images of handwritten digits, via torchvision. 60,000 train images for both models; held-out test images for every evaluation number above. CC BY-SA 3.0.

**Preprocessing.** Scaled to [0, 1]. No augmentation, no normalisation to mean/std — the VAE's decoder ends in a sigmoid and its reconstruction term is a Bernoulli likelihood, both of which assume pixels in [0, 1]; the DDPM rescales to [−1, 1] itself, where the noise schedule expects to operate. Both models therefore see identical data, which is what makes the comparison a comparison.

**Limitations.** Centred, size-normalised, single-digit, grayscale. Nothing learned here transfers to natural images, and the evaluation metrics were designed for natural images.

---

## Model card

| | VAE | DDPM |
|---|---|---|
| Parameters | 220,385 | 1,304,257 |
| Training | 20 epochs, 10.2 min, CPU | 20 epochs, 185.1 min, CPU |
| Objective | ELBO | ε-prediction MSE |
| Sampling | 1 forward pass | 2–200 steps, DDIM eta=0 |
| Seed | 42 | 42 |

**Intended use.** A teaching demonstration of how two families of generative model differ, and of what a provenance trail can and cannot establish.

**Not intended for.** Anything resembling a photograph, any image of a person, any downstream training set. These models produce 28×28 grayscale digits and nothing else.

**Limitations.** Neither model is conditioned, so you cannot request a particular digit. Both produce malformed digits a noticeable fraction of the time, the diffusion model somewhat more often than its FID advantage suggests. Evaluation used 1,000 samples, small enough that FID is visibly biased.

---

## Data persisted / not persisted

| | persisted | not persisted |
|---|---|---|
| **The generated image** | — | **Never.** Returned to the caller, never written |
| SHA-256 of the image | 64 hex characters | — |
| Thumbnail | 14×14 PNG, base64 | the 28×28 artifact |
| Generation settings | seed, denoising steps, latent *summary* | the latent vector itself |
| Signed manifest | one per sample | the private key |
| **Uploads to Reconstruct** | — | **Nothing at all.** Not even a hash row |

### The hashed-versus-thumbnail policy, and why the 4 KB cap is not enough

The brief requires that `samples` never store raw image bytes — only a hash, generation parameters, and a base64 thumbnail under 4 KB. The schema enforces the size with a `CHECK` constraint, so an oversized thumbnail is a rejected insert rather than a drifting convention.

But at 28×28 a PNG is a few hundred bytes, so a *full-resolution* "thumbnail" would never trip a 4 KB limit — and the thing in the database would be byte-identical to the artifact the manifest commits to. We stored exactly that until a test caught it. The stored preview is now capped at **14×14, half resolution**, which makes "the database never holds the generated image" literally true rather than technically defensible. `tests/test_api.py` asserts the stored preview is strictly smaller than, and different from, the delivered bytes.

**The latent summary is a summary on purpose.** `samples.latent_summary` records the latent's norm, its dimensionality, and for interpolations the alpha and endpoint seeds. It does not record the vector. A 16-dimensional latent plus the decoder *is* the image — storing it would be storing a recoverable encoding of the thing we just said we do not keep.

**Access.** `service_role` writes, and lives only in `.env` and Render's environment. `anon` reads all three tables and writes nothing — a deliberate decision, not an oversight: these tables hold machine-generated digits and signed statements about them, and public readability is what makes the audit trail auditable. `002` states the grants explicitly rather than relying on project defaults, because Postgres checks table privileges *before* row-level policies and a policy without a grant fails with `42501`.

---

## API

| endpoint | purpose |
|---|---|
| `POST /sample_vae` | Random samples, or a latent interpolation between two seeds |
| `POST /sample_ddpm` | Samples with a caller-chosen step count, optional denoising trajectory |
| `POST /reconstruct_vae` | Encode an uploaded image and decode it; logs only its hash |
| `GET /samples` | Recent samples joined to runs and manifests |
| `GET /metrics` | FID, IS and the dataset card from `runs`, with caveats attached |
| `GET /provenance/{sample_id}` | The signed manifest, with a verification result and the public key |
| `GET /healthz` · `GET /version` | Liveness; what is actually being served |

All images are returned as base64 PNGs. The hash in every response is of **those exact bytes** — encode once, hash, sign, return the same bytes. Any re-encoding between hashing and the response would produce manifests that fail against the image the user is holding.

---

## Tests

**27 tests**, green in CI on every push. CI has no secrets: the suite generates an ephemeral signing key and stubs the database, and the one test that needs a live Supabase skips.

| file | what it covers |
|---|---|
| `test_sampling.py` | **Shape** on `/sample_vae` (count, 28×28, single channel); **determinism** on `/sample_ddpm` under a fixed seed; that a different seed *and* a different step count each change the image; that `/reconstruct_vae` writes nothing |
| `test_manifest.py` | **Manifest schema**; signature verification; that four separate tamperings each break it; that a signature cannot be lifted onto another manifest; that canonicalisation is key-order independent |
| `test_api.py` | Validation; the **Supabase-outage path** — images and signatures still returned, `logged: false`, failure counted; that `/samples` 503s rather than returning an empty list; that no image bytes reach the database |
| `test_supabase_roundtrip.py` | **Live round trip**: write a sample and its manifest, fetch by `sample_id`, verify the signature survives the jsonb round trip; that a tampered stored manifest fails; that the 4 KB cap is enforced by Postgres |

The round-trip test earns its keep on one specific risk: signatures are computed over canonicalised JSON, and Postgres `jsonb` returns keys in its own order. If canonicalisation were not order-independent, every stored manifest would fail verification after a round trip — and the failure would look exactly like tampering.

---

## Reproducing

```bash
py -3.12 -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r requirements-dev.txt

# .env needs SUPABASE_URL, SUPABASE_SERVICE_KEY, SIGNING_PRIVATE_KEY
# Run db/migrations/001_genstudio.sql in the Supabase SQL editor

python -m src.keys          # generate the Ed25519 keypair, paste into .env
python -m src.vae           # ~10 min
python -m src.ddpm          # ~185 min
python -m src.evaluate      # ~15 min; caches Inception features
pytest -q
```

Training curves, sample grids, the denoising trajectory and `evaluation.json` are all committed under `artifacts/`.

---

## Engineering report

### Engineering analysis and justification

**(a) Which model produced sharper images — the diffusion model, decisively, and for a structural reason.**

Both FID implementations agree: torch-fidelity puts the DDPM at 30.67 against the VAE's 39.06, our own Inception at 27.64 against 49.85. The paired subsample difference, computed against a shared reference set so that sample-size bias cancels, is **+22.00 with a 95% interval of [+19.21, +24.75]** — nowhere near zero. By eye the gap is visible too: the VAE's strokes are soft and its digits have a characteristic smudge, while the diffusion samples have hard edges and more varied handwriting.

The reason is in the objectives rather than the architectures. A VAE's reconstruction term is an expectation over a distribution of plausible outputs, and it must commit to one image in a single decoder pass. The optimum of a squared or Bernoulli loss under uncertainty is an average, and the average of several plausible digits is a blur. A diffusion model never faces that question. Each of its steps only has to make an image slightly less noisy — a local, easy question asked fifty times — so it is never forced to average across alternatives it cannot distinguish.

The honest qualification: the DDPM also produces more outright failures, shapes that are not digits at all. FID rewards distributional coverage and is relatively forgiving of occasional nonsense; a human asked "is this a digit" would be less so. "Sharper" is well supported. "Better for every purpose" is not.

**(b) Which was faster to sample from — the VAE, by three orders of magnitude.**

**0.09 ms per image against 144.12 ms**, a factor of **1,676**, measured on the same CPU in the same run. This is not an implementation detail that could be optimised away: the VAE runs one forward pass through a 220k-parameter decoder, and the DDPM runs fifty forward passes through a 1.3M-parameter UNet. The ratio is roughly (50 steps) × (6× the parameters), and it falls out of the method.

The step count is exposed to the caller precisely because it is the dial on that trade. Ten steps is five times faster and visibly rougher. The same seed at a different step count produces a *different* image, which is why the manifest records both — a reproduction instruction that omitted the step count would not reproduce anything.

**(c) Which was more stable to train — both were stable, and the interesting answer is that they fail in different ways.**

Neither diverged. The VAE's ELBO improved monotonically across all 20 epochs with held-out tracking training almost exactly (−99.67 against −99.65), so there was no overfitting and no instability. The DDPM's loss fell from 0.08967 to 0.03907 with only two upticks of less than 0.0001.

That near-equality is itself the finding, and it comes from the objectives. The DDPM's loss is a denoising *regression* with a bounded target — the network predicts noise it was handed, so there is always a correct answer and a well-conditioned gradient. The classic instability story in generative modelling belongs to GANs, where two networks chase a moving objective; diffusion models replaced that dynamic with supervised regression, which is most of why they took over.

The VAE's instability risk is different and specific: **posterior collapse**, where the KL term is driven to zero, the latent is ignored, and samples become identical mush. We instrumented for it. The KL settled at 24.35 nats and held, so it did not occur — but it would not have shown up in the ELBO as a failure, which is why it was worth watching separately.

What differed was not stability but **cost**: 185.1 minutes against 10.2, an 18× gap, for 5.9× the parameters.

**(d) What the FID/IS gap actually means here — less than the numbers suggest.**

FID and Inception Score both push images through an Inception network trained on 1,000 classes of colour photographs. A 28×28 grayscale digit bilinearly upsampled to 299×299 is far outside that distribution, and the features being compared were never learned for anything like this. Three pieces of evidence from our own runs make the limits concrete.

The same model scores differently depending on how many samples you use — VAE 82.9 at n=125, 49.9 at n=1000, monotone throughout. FID is biased upward when the covariance is estimated from few points, so any single value is a number at one sample size, not a property of a model. This also invalidated our first uncertainty estimate: bootstrapping with replacement duplicates items, shrinks the effective sample, and produced intervals lying entirely above their own point estimates.

Two implementations of the identical metric disagree by a factor of 2.6 on the size of the gap, +8.39 against +22.22, on the same images.

And Inception Score cannot separate the models at all — 1.987 ± 0.075 against 2.054 ± 0.126 — because no ImageNet class is a handwritten digit, so the class distribution is diffuse for both and the metric has nothing to measure.

The defensible claim is therefore narrow and worth stating precisely: under two independent feature extractors, with a paired interval excluding zero, the diffusion model's sample distribution is **closer to real MNIST** than the autoencoder's. Any statement about *how much* closer is unsupported, and the absolute values are not comparable to published FIDs on natural images.

### Ethical reflection

**The harm.** This pipeline at MNIST scale is harmless; the pipeline is the point. Replace the dataset, raise the resolution, add conditioning, and the same code generates photographs of events that did not happen and people who do not exist, at a marginal cost of fractions of a cent. The realistic harm is not one spectacular forgery but **volume**: fabricated images cheap enough to flood a dispute, so that no individual claim need be believed for the overall effect — exhausting a reader's ability to distinguish anything — to land. The second-order harm follows, the "liar's dividend": once convincing fakes are ubiquitous, genuine evidence can be dismissed as synthetic.

**How C2PA and watermarking partially help.** Content provenance attacks the problem from the honest end. If a camera signs what it captured and a model signs what it generated, a reader can ask what a file claims about itself. Watermarking attacks a different piece: a statistical signal embedded in the pixels, which survives re-encoding and cropping in a way a hash cannot, and lets a detector flag generated content *without* the generator's cooperation at read time. They are complements — provenance is a strong claim that is fragile to editing; watermarking is a weak claim that is robust to it.

Both are partial in the same way: a bad actor simply does not sign and does not watermark. Neither closes the gap; they raise the cost of looking legitimate.

**What our manifest actually proves.** If the Ed25519 signature verifies against the published key, three things hold: this service issued the statement; the statement is unaltered since signing; and it is about an image whose SHA-256 matches `content_binding`. Because the sampler is deterministic at eta = 0, the recorded seed and step count are also a reproduction recipe — anyone with the checkpoint can regenerate the image and compare bytes.

**What it does not prove.** It does not prove *who we are*: anyone can generate a keypair and sign anything, and binding a key to a real identity requires a certificate chain anchored in a trust list this project does not have. It says nothing about an image whose hash differs — resize, re-encode, screenshot, and the commitment fails, which means provenance is destroyed by entirely innocent operations. It says nothing about images with no manifest, and absence of provenance is evidence of nothing. And it does not make the content true: a signed manifest is a claim we make about our own output, and a bad actor signs their own lies just as validly.

**What a downstream consumer needs.** The image bytes, the manifest, the signature, and the public key — all four, and the canonicalisation rule, since the signature covers sorted-key JSON with no whitespace and any other serialisation fails. Then two separate checks: does the signature verify, and does your copy hash to `content_binding.value`? They answer different questions. A valid signature with a mismatched hash means the statement is authentic and about a *different* image, which is not the same situation as a forgery. And beyond all of that, the consumer needs something this project cannot supply: a reason to believe the key belongs to an entity whose word is worth anything.

### Worldview reflection

> "Therefore, having put away falsehood, let each one of you speak the truth with his neighbor." — Ephesians 4:25

The verse is addressed to the speaker, not the listener. It does not instruct anyone to detect lies; it instructs each person to put away their own. That turns out to be exactly the shape of what a provenance manifest can do, and exactly the shape of what it cannot.

What a stranger can verify from ours: that this service issued this statement, that nobody has edited it since, that it concerns an image whose hash they can compute themselves, and — because the sampler is deterministic — that the recorded seed and step count really do regenerate it. All of that without asking us for permission, which is the property that makes it worth anything at all. Verification that requires the claimant's cooperation is not verification.

What no stranger can verify: that we are who the key implies, since we published the key and nothing anchors it to a person. That an edited copy came from here, since a single changed pixel breaks the binding. That an image *without* a manifest is human-made, since silence is not evidence. Or that anything we assert is true, since the signature protects the integrity of a claim, not its honesty.

Which leaves provenance doing something narrower and more useful than "stopping deepfakes." It makes a speaker's own claims checkable. Building generative models well, under this standard, is less about building a detector and more about refusing to add to the volume of convincing untrue things — and, when you do add to it, labelling your own work in a form that does not depend on being trusted. That is a discipline rather than a technology, and the verse puts the obligation exactly where this project found it: on the one doing the speaking.

*(Report: ~1,440 words)*

---

## Contributions

**Lal Ruata** — sole contributor. Supabase schema, RLS policies and explicit grants; VAE implementation, training and ELBO instrumentation; DDPM implementation with cosine schedule and deterministic DDIM sampling; the FID/IS evaluation including the low-rank SVD identity that made resampling affordable and the diagnosis of the biased-bootstrap error; Ed25519 signing and the C2PA-style manifest format; the eight-endpoint FastAPI service and its Render deployment; the seven-tab Streamlit dashboard and its Streamlit Cloud deployment; the 27-test suite and GitHub Actions CI; this documentation; and the recorded presentation.

**Video walkthrough:** *[PASTE VIDEO LINK HERE]*