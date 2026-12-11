-- 001_genstudio.sql
--
-- Three tables, and one rule that shapes all of them: this database never
-- holds a generated image. It holds a SHA-256 hash of the image bytes, the
-- parameters that would reproduce it, and a thumbnail small enough to be
-- a reference rather than a copy. The hash is what a provenance manifest
-- commits to; the thumbnail is what a human needs to recognise the row.
--
-- Grants are stated explicitly rather than inherited from project
-- defaults. Postgres checks table privileges BEFORE any row-level policy,
-- so a policy without a grant fails with 42501 and a grant without a
-- policy returns zero rows. Both gates must pass and both are written
-- down here.

-- ---------------------------------------------------------------------
-- runs: one row per trained model, with its evaluation
-- ---------------------------------------------------------------------
create table if not exists public.runs (
    id                   bigserial primary key,
    model_family         text not null
                         check (model_family in ('vae', 'ddpm', 'gan')),
    name                 text not null,
    dataset              text not null default 'mnist',
    hyperparameters      jsonb not null default '{}'::jsonb,

    -- Fréchet Inception Distance: lower is better. Nullable because a run
    -- is persisted when training finishes, and evaluation comes later.
    fid                  numeric(10, 4),
    fid_ci_low           numeric(10, 4),
    fid_ci_high          numeric(10, 4),

    -- Inception Score: higher is better. Reported with its own std, which
    -- is part of the metric's definition rather than a bootstrap.
    inception_score      numeric(10, 4),
    inception_score_std  numeric(10, 4),
    is_ci_low            numeric(10, 4),
    is_ci_high           numeric(10, 4),

    n_eval_samples       integer,
    training_duration_s  numeric(10, 2),
    epochs               integer,
    n_params             bigint,
    final_loss           numeric(12, 6),
    seed                 integer not null default 42,
    device               text,
    checkpoint_path      text,
    notes                text,
    created_at           timestamptz not null default now()
);

-- ---------------------------------------------------------------------
-- samples: what was generated, never the image itself
-- ---------------------------------------------------------------------
create table if not exists public.samples (
    id                   bigserial primary key,
    run_id               bigint not null references public.runs(id),

    -- SHA-256 of the exact PNG bytes returned to the caller. This is the
    -- value a provenance manifest signs, so it must be the hash of what
    -- was actually delivered, not of some intermediate tensor.
    sample_hash          text not null
                         check (char_length(sample_hash) = 64),

    generation_seed      bigint not null,

    -- DDPM: how many denoising steps were actually run.
    denoising_steps      integer,

    -- VAE: a summary of the latent vector -- its norm and dimensionality,
    -- plus the interpolation endpoints when the sample came from a walk
    -- between two latents. Deliberately a summary: storing the full latent
    -- would be storing a recoverable encoding of the image.
    latent_summary       jsonb,

    -- A thumbnail, hard-capped by the schema rather than by convention.
    -- 4 KB of base64 is roughly a 64x64 PNG; enough to recognise a digit,
    -- nowhere near the original. The constraint is the policy.
    thumbnail_b64        text
                         check (thumbnail_b64 is null
                                or char_length(thumbnail_b64) <= 4096),

    width                integer not null default 28,
    height               integer not null default 28,
    latency_ms           numeric(10, 2),
    environment          text not null default 'local',
    created_at           timestamptz not null default now()
);

create index if not exists samples_run_id_idx on public.samples (run_id);
create index if not exists samples_created_at_idx
    on public.samples (created_at desc);
create index if not exists samples_hash_idx on public.samples (sample_hash);

-- ---------------------------------------------------------------------
-- provenance_manifests: one signed statement per sample
-- ---------------------------------------------------------------------
create table if not exists public.provenance_manifests (
    id                   bigserial primary key,

    -- One manifest per sample, enforced. A sample with two signed
    -- manifests is a sample whose provenance is ambiguous, which is worse
    -- than having none.
    sample_id            bigint not null unique
                         references public.samples(id),

    signed_manifest_json jsonb not null,
    signature            text not null,
    signature_alg        text not null default 'Ed25519',

    -- Which key signed it. A signature nobody can attribute to a key is
    -- a decoration, not evidence.
    public_key_id        text not null,
    signed_at            timestamptz not null default now()
);

create index if not exists manifests_sample_id_idx
    on public.provenance_manifests (sample_id);

-- ---------------------------------------------------------------------
-- Row-level security
-- ---------------------------------------------------------------------
alter table public.runs                 enable row level security;
alter table public.samples              enable row level security;
alter table public.provenance_manifests enable row level security;

-- The Sample Audit tab is the point of this product: anyone holding the
-- public key should be able to check a manifest. All three tables are
-- readable by anon BY DESIGN -- they contain no private data, only
-- machine-generated digits and statements about them. That is a different
-- decision from the spam project, and it is a decision, not an oversight.
drop policy if exists runs_anon_read on public.runs;
create policy runs_anon_read on public.runs
    for select to anon using (true);

drop policy if exists samples_anon_read on public.samples;
create policy samples_anon_read on public.samples
    for select to anon using (true);

drop policy if exists manifests_anon_read on public.provenance_manifests;
create policy manifests_anon_read on public.provenance_manifests
    for select to anon using (true);

-- ---------------------------------------------------------------------
-- Grants
-- ---------------------------------------------------------------------
grant usage on schema public to service_role, anon;

grant select, insert, update, delete
    on public.runs, public.samples, public.provenance_manifests
    to service_role;
grant usage, select on all sequences in schema public to service_role;

-- anon reads, and only reads. No insert, no update, no delete: a browser
-- must never be able to add a sample or a manifest, or the audit trail
-- means nothing.
grant select on public.runs, public.samples, public.provenance_manifests
    to anon;