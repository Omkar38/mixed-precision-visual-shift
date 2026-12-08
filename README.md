# Mixed Precision Allocation Under Visual Distribution Shift

**Omkar Lashkare, Kaushal Satish Shelke, Gauri Chabukswar** — CSE590-01, Fall 2026.

**Question:** under the same model-weight memory limit, does a compression
setting chosen using clear images still work well on darker or blurrier images?

A small vision-language model has three parts — a vision encoder, a connector,
and a language backbone — and each one's weights can be stored at 4-bit NF4 or
FP16 independently. That gives eight configurations. Standard practice picks the
best one by testing on clean benchmark photos. This project measures whether
that choice survives when the deployed images are dark or blurry.

The headline number is a single subtraction, on the same degraded test set:

> **Δ = accuracy of the configuration chosen using degraded images − accuracy of
> the configuration chosen using clean images**

A positive Δ means clean-image selection cost real accuracy. A Δ near zero means
the choice is portable, which confirms an assumption the field currently makes
without evidence. **Both outcomes are reportable results.**

## Results

The CelebA core design is **complete**: 1,102 questions × 5 conditions × 8
configurations = **44,080 answers**, identical variant sets across all eight
candidates, a single runtime signature and manifest checksum throughout,
**zero invalid outputs**, and no missing cell. Every comparison is paired.

### Only the language backbone matters

| Component → NF4 | Net effect (FP16 − NF4) | Range | Answers changed per pair |
|---|---:|---|---:|
| Vision encoder | −0.09 pp | [−0.15, −0.02] | 35–52 |
| Connector | −0.09 pp | [−0.15, −0.02] | 8–10 |
| Language backbone | **+1.96 pp** | [+1.92, +2.05] | 190–208 |

The identical net effect for vision and connector is a coincidence of
aggregation, not identical behaviour. Quantizing the vision encoder flips 35–52
answers per pair but close to symmetrically, so the net is −19 across the four
pairs; the connector flips only 8–10. The vision encoder is **not**
insensitive — NF4 visibly perturbs it — the perturbations just cancel.

Accuracy over all 5,510 variants. Every FP16-backbone configuration beats every
NF4-backbone configuration, and all-FP16 is not the most accurate:

| Vision | Connector | Backbone | Accuracy |
|---|---|---|---:|
| NF4 | NF4 | FP16 | **0.9294** |
| FP16 | NF4 | FP16 | 0.9283 |
| NF4 | FP16 | FP16 | 0.9283 |
| FP16 | FP16 | FP16 | 0.9281 |
| NF4 | NF4 | NF4 | 0.9098 |
| FP16 | NF4 | NF4 | 0.9091 |
| NF4 | FP16 | NF4 | 0.9091 |
| FP16 | FP16 | NF4 | 0.9076 |

### Δ is zero or near zero everywhere

Across all seven feasible caps and all four target severities — 28 selection
contrasts — the largest Δ is **+0.40 pp** and **no interval excludes zero**.
Selecting on degraded development data never beat selecting on clean data. At
the 4.49 GB cap under dark-2 it was slightly *worse*: −0.20 pp [−0.99, +0.40].

### Two regimes, and only one is a strong result

Reporting "Δ ≈ 0" alone would overstate the finding, because selection
stability differs sharply across caps. Modal frequency is the fraction of 500
cluster-bootstrap resamples in which the winner is the modal candidate, ranging
over clean and degraded selection and all four severities:

| Cap | Eligible | Selected | Modal frequency | Δ (pp) |
|---|---|---|---|---|
| 1.59 GB | 2 | nf4/fp16/nf4 | 66% | 0.00 to +0.20 |
| 2.15 GB | 3 | nf4/fp16/nf4 | 51–79% | 0.00 to +0.40 |
| 2.18 GB | 4 | nf4/fp16/nf4 | 51–79% | 0.00 to +0.40 |
| **3.87 GB** | 5 | **nf4/nf4/fp16** | **98.6–100%** | **0.00** |
| **3.90 GB** | 6 | **nf4/nf4/fp16** | **98.6–100%** | **0.00** |
| 4.46 GB | 7 | nf4/nf4/fp16 | 56–90% | 0.00 |
| 4.49 GB | 8 | nf4/nf4/fp16 | 43–90% | −0.20 to 0.00 |

At 3.87 and 3.90 GB exactly one FP16-backbone candidate is affordable, and
selection finds it in 98.6–100% of resamples under clean selection, degraded
selection, and all three mixtures. **This is the only regime that supports the
strong reading:** the choice is decisive, and it is the same choice regardless
of which images informed it. Elsewhere the eligible candidates are
statistically tied, so Δ ≈ 0 means the choice is *inconsequential* rather than
transferable. Under dark-2 at the top cap the modal frequency is 43.4%, which
is no decision at all.

### Practical recommendation

Quantize the vision encoder **and** the connector to NF4 — saving **621 MB** at
a measured cost of 0.09 pp each — and spend the entire precision decision on
the language backbone.

### Honest limitations

- **The severities were too mild.** The corruptions moved accuracy only 0.68 pp,
  and both darkness levels scored *above* clean. That leaves almost no room for
  the configuration choice to interact with the shift, and it is the single
  biggest threat to the study's informativeness. A third, harsher severity per
  corruption is configured but needs a model-blind answerability review first.
- **Within-cap equivalence.** At five of seven caps a null cannot distinguish
  "the choice transfers" from "there was no real choice."
- **The connector is one module** holding 0.9% of weights, so a null there
  cannot separate "precision does not matter" from "this lever is too small."
- **Two levels only.** FP16/NF4 gives eight budget points, and which caps matter
  is decided almost entirely by whether the backbone fits in FP16.
- **One domain.** POPE-COCO was prepared and validated but not evaluated.

Full write-up: **[docs/M4_RESULTS.md](docs/M4_RESULTS.md)**. Machine-readable
reports: `results/analysis-{dark-1,dark-2,blur-1,blur-2}.json`.

## Current state

| Milestone | State |
|---|---|
| **M0** — environment and access | **Done.** macOS development and Colab CUDA environments pinned and measured |
| **M1** — component-control audit | **Accepted.** All 8 configurations audited, reproduced byte-for-byte on T4 and L4 |
| **M2** — data and corruption pipeline | **Done.** POPE-COCO and CelebA validated on real data |
| **M3** — pilot, cache, protocol freeze | **Done.** Resumable cache, strict parser, frozen prompt and decoding |
| **M4** — selection and statistics | **Done.** 44,080 answers analysed at 7 caps × 4 severities |
| **M5** — main runs and report | **CelebA complete.** POPE-COCO not evaluated |

### What M1 established

Independent component control is measured, not assumed. All 331 supported
linear modules converted exactly as requested — 162 vision, 1 connector, 168
backbone — with zero mismatches, zero unclassified quantized modules, eight
distinct effective signatures, and `lm_head` preserved at FP16 throughout.

Measured weight storage, with per-component savings that are **exactly
additive**, confirming the three controls do not contaminate each other:

| Vision | Connector | Backbone | Weight bytes |
|---|---|---|---:|
| NF4 | NF4 | NF4 | 1,556,898,080 |
| NF4 | FP16 | NF4 | 1,587,421,408 |
| FP16 | NF4 | NF4 | 2,147,801,504 |
| FP16 | FP16 | NF4 | 2,178,324,832 |
| NF4 | NF4 | FP16 | 3,872,143,136 |
| NF4 | FP16 | FP16 | 3,902,666,464 |
| FP16 | NF4 | FP16 | 4,463,046,560 |
| FP16 | FP16 | FP16 | 4,493,569,888 |

The three savings — 590,903,424 for the vision encoder, 30,523,328 for the
connector, 2,315,245,056 for the backbone — sum to exactly the gap between the
all-FP16 and all-NF4 totals. If the controls interfered this would not come out
exact. The audit reproduced byte-for-byte on a T4 (compute capability 7.5) and
an L4 (8.9), so the memory caps are hardware-independent.

Full report: [docs/M1_MAC_FINDINGS.md](docs/M1_MAC_FINDINGS.md).

## Start here

1. [docs/M4_RESULTS.md](docs/M4_RESULTS.md) — the completed experiment: numbers, regimes, and limitations.
2. [docs/PROJECT_DEEP_DIVE.md](docs/PROJECT_DEEP_DIVE.md) — plain-English explanation, technical deep dive, and hardware requirements. Also available as a PDF.
3. [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — full project definition, measurement, and controls.
4. [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — ordered milestones with acceptance criteria.
5. [AGENTS.md](AGENTS.md) — instructions shared by coding agents; `CLAUDE.md` imports it.

Record progress in [docs/live_STATUS.md](docs/live_STATUS.md) and protocol
decisions in [docs/DECISIONS.md](docs/DECISIONS.md).

## Requirements

**An NVIDIA GPU is mandatory.** bitsandbytes NF4 has no Apple Silicon or CPU
backend, so without CUDA there is no 4-bit configuration and no experiment.
Apple Silicon is usable for code, unit tests, module audits, and FP16 CPU
loading only.

| Resource | Minimum | Validated |
|---|---|---|
| GPU | NVIDIA 8 GB, compute capability ≥ 7.5 | Tesla T4 (CC 7.5) and L4 (CC 8.9) |
| System RAM | 16 GB | — |
| Disk | 25 GB free | — |
| Python | 3.11+ | 3.11.17 (dev) / 3.13.16 (Colab) |
| Transformers | **4.52.4** | 5.20.1 breaks SmolVLM image-token merging |
| torch | **≥ 2.5** | 2.5.1 — below this, transformers 4.52.4 dereferences a `None` parallel-style table |
| bitsandbytes | CUDA build | 0.50.2 |
| Pillow | **pinned** | 11.3.0 — the version enters the cache key |

The full 44,080-answer sweep ran at batch size 1 on Colab L4 and T4 at roughly
0.87 s and 1.70 s per answer respectively. The largest configuration peaked at
4.957 GiB reserved, so 8 GB is viable with headroom.

## Running it

```bash
conda env create -f environment-macos.yml
conda activate mpvs-m1
python -m pip install -e .
PYTHONPATH=src python -m pytest -q
python scripts/preflight.py --output artifacts/preflight.json
```

`scripts/preflight.py` is a dependency-free environment inventory; it downloads
nothing and runs no inference.

A single `mpvs` CLI covers the audit, the data pipeline, inference, and
analysis:

```bash
mpvs candidates                  # print the stable requested candidate grid
mpvs audit                       # audit one freshly loaded candidate
mpvs summarize                   # summarize isolated candidate audit JSON
mpvs m2-normalize-pope           # normalize one POPE sampling variant
mpvs m2-normalize-celeba         # normalize selected CelebA attribute questions
mpvs m2-split                    # deterministic group-disjoint split manifests
mpvs m2-validate-splits          # image, identity, question, and group leakage
mpvs m2-expand-variants          # expand a manifest with explicit corruption specs
mpvs m2-validate-answerability   # model-independent corrupted-pilot decisions
mpvs m3-run                      # run one candidate against a variant manifest
mpvs m4-analyze                  # selection, Δ, and cluster bootstrap at every cap
```

Reproducing the analysis from the prediction cache:

```bash
mpvs m4-analyze \
  --cache <prediction-cache-dir> \
  --audit-summary <audit-summary.json> \
  --target-kind gaussian_blur --target-severity-id blur-2 \
  --output results/analysis-blur-2.json
```

`--target-kind` takes the corruption kind as recorded in the cache —
`darkness` or `gaussian_blur` — not the severity prefix. Passing `dark` or
`blur` yields an empty development budget and an immediate error.

Report figures are regenerated from the analysis reports with:

```bash
python scripts/make_figures.py <output-dir> results
```

For the GPU audit, open
[notebooks/m1_colab_cuda_nf4.ipynb](notebooks/m1_colab_cuda_nf4.ipynb) in Colab,
select a T4, and run all cells. The end-to-end Colab pipeline is
[notebooks/mpvs_final_colab.ipynb](notebooks/mpvs_final_colab.ipynb).

## Pipeline

| Stage | Contents |
| --- | --- |
| Input | Images, yes/no questions, labels, split and group identifiers, a pinned checkpoint, candidate precision settings |
| Processing | Split originals into disjoint groups, then corrupt; audit and evaluate fixed configurations; select settings using development data only, under measured memory caps |
| Output | Cached predictions, configuration audit, memory and runtime measurements, selection decisions, accuracy differences with cluster-aware uncertainty |

Two invariants carry the study. **Split before corrupting**, by original image
for POPE-COCO and by identity for CelebA, so no image or person straddles a
split and every corrupted variant inherits its original's split. And **never
consult test accuracy during selection** — both Δ terms come from development
data.

Uncertainty uses a paired cluster bootstrap that resamples whole identity
groups. Clustering is mandatory here: the five conditions of one image are not
five independent observations, and treating them as such would shrink intervals
by roughly the square root of the cluster size and manufacture significance.

### Caching

Every answer is written to an append-only cache keyed on the model and
processor revisions, the realized quantization signature, the source image
checksum, the variant manifest checksum, the corruption specification, the
prompt and decoding settings, and a runtime package signature. The key is
deliberately complete: an incomplete key would silently serve one
configuration's answers for another.

This was not hypothetical. Rebuilt Colab runtimes shipped a newer Pillow, which
changed the runtime signature and turned every existing answer into a cache
miss. The 1,092 overlapping answers agreed in all 1,092 cases, so nothing was
contaminated, but compute was wasted until the package versions were pinned.

### Data

POPE-COCO is validated against the official files: 3,000 questions over 500
images per sampling variant, balanced 1,500/1,500, six questions per image, no
duplicate IDs, no missing images, deterministic normalization. It was prepared
and validated but **not evaluated**. CelebA annotation files match their
published MD5 values — 202,599 images, 40 attributes, 10,177 identities — and
the evaluated subset draws on 1,102 distinct images. 615 identities carry
inconsistent `Male` labels, documented as source label noise rather than
repaired.

See [docs/M2_PIPELINE.md](docs/M2_PIPELINE.md) and
[docs/M2_REAL_DATA_VALIDATION.md](docs/M2_REAL_DATA_VALIDATION.md).

## Open decisions

- **The deferred third severities** (darkness 0.25, blur 1.5) in
  `configs/m2/celeba-corruptions-v2.json`. These require a model-blind
  answerability review before they can be scored — see
  `scripts/m2_pilot_review.py`. Running them is the one change that would make
  the null informative rather than merely true.
- **POPE-COCO evaluation**, which would show whether the component ranking is
  specific to face attributes.
- **NF4 double quantization**, currently off and costing ~128 MB of metadata.
  Turning it on would shift every measured cap.
- **Blur severity units.** The Gaussian radius is in absolute pixels, so one
  radius is far stronger on a ~178 px CelebA crop than on a ~640 px COCO image.
  Either define it relative to the short edge or treat severities as per-domain.

## Data and outputs

Keep dataset images under `data/`, model weights under `models/`, and generated
results under `artifacts/` or `runs/`. These paths are Git-ignored. Commit code,
configuration, small permitted split manifests, and report summaries
deliberately. Do not commit CelebA images, model weights, credentials, or full
prediction dumps.

CelebA carries a research-use agreement. No images are redistributed with this
work; the tracked analysis reports contain aggregates only, with no filenames or
per-variant rows.

## Original proposal

[Google Docs — Final tab](https://docs.google.com/document/d/1gtlE4NJRYpqTqe1G5gV5SIBgzHL_DG9FJyWphVvco9Q/edit?tab=t.9i03s424878a),
captured in [docs/PROPOSAL_SNAPSHOT.md](docs/PROPOSAL_SNAPSHOT.md).

This repository expands the proposal into implementation instructions. It does
not claim professor approval. Changes to the scientific scope must be recorded
in the decision log.
