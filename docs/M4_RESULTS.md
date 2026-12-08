# M4 results: the complete CelebA sweep

Status: **experiment completed** on the CelebA core design. Numbers below come
from the finished prediction cache and the four analysis reports in `results/`.

## What was run

The frozen design completed in full.

| Quantity | Value |
| --- | --- |
| Questions | 1,102 |
| Conditions | 5 (clean, dark-1, dark-2, blur-1, blur-2) |
| Candidates | 8 (vision x connector x language, each FP16 or NF4) |
| Variants per candidate | 5,510 |
| Answers | **44,080** |
| Missing cells | 0 |
| Invalid answers | **0** |
| Distinct runtime signatures | 1 (`717b1d28...`) |
| Distinct manifest checksums | 1 (`60215b51...`) |

Every candidate covers an identical variant set, so every comparison is paired.
One runtime signature across all rows means no answer was produced under a
drifted preprocessing or package configuration.

Execution was on Colab L4 and T4 at batch size 1 (~0.87 s/answer on L4,
~1.70 s on T4). Runtimes were reclaimed repeatedly; candidates were advanced in
lockstep so the paired intersection grew monotonically rather than stranding
answers behind a lagging candidate.

## Component effects

Accuracy over all 5,510 variants:

| Vision | Connector | Language | Accuracy |
| --- | --- | --- | --- |
| NF4 | NF4 | FP16 | 0.9294 |
| FP16 | NF4 | FP16 | 0.9283 |
| NF4 | FP16 | FP16 | 0.9283 |
| FP16 | FP16 | FP16 | 0.9281 |
| NF4 | NF4 | NF4 | 0.9098 |
| FP16 | NF4 | NF4 | 0.9091 |
| NF4 | FP16 | NF4 | 0.9091 |
| FP16 | FP16 | NF4 | 0.9076 |

Every FP16-backbone candidate beats every NF4-backbone candidate. The all-FP16
model is not the most accurate one.

Isolating each component (averaged over the four pairs differing only in it):

| Component | FP16 - NF4 | Range | Answers changed per pair |
| --- | --- | --- | --- |
| Vision encoder | -0.09 pp | [-0.15, -0.02] | 35-52 |
| Connector | -0.09 pp | [-0.15, -0.02] | 8-10 |
| Language backbone | +1.96 pp | [+1.92, +2.05] | 190-208 |

The identical net effect for vision and connector is a coincidence of
aggregation and must not be read as identical behaviour. Quantizing the vision
encoder flips 35-52 answers per pair (0.6-0.9%), but close to symmetrically, so
the net is -19 answers across the four pairs. The connector flips only 8-10
(0.15%). The vision encoder is not insensitive; its perturbations cancel. The
connector genuinely does almost nothing, which is consistent with it being a
single linear module holding 0.9% of the weights.

## Condition effects

Mean accuracy over the eight candidates:

| Condition | Accuracy |
| --- | --- |
| clean | 0.9179 |
| dark-1 (0.6) | 0.9225 |
| dark-2 (0.35) | 0.9204 |
| blur-1 (0.5) | 0.9171 |
| blur-2 (1.0) | 0.9157 |

Total spread is 0.68 pp, and both darkness levels score *above* clean. The
shift these severities induce is very small.

## Delta

Across all seven feasible caps and all four target severities (28 selection
contrasts), the largest magnitude is 0.40 pp and **no interval excludes zero**.
Selecting on degraded development data never beat selecting on clean data.

Representative (target = `gaussian_blur` / `blur-1`):

| Cap | Eligible | Source-selected | Target-selected | Delta | 95% CI |
| --- | --- | --- | --- | --- | --- |
| 1.59 GB | 2 | nf4/fp16/nf4 | nf4/nf4/nf4 | +0.20 | [+0.00, +0.61] |
| 2.15 GB | 3 | nf4/fp16/nf4 | fp16/nf4/nf4 | +0.40 | [-0.20, +1.21] |
| 2.18 GB | 4 | nf4/fp16/nf4 | fp16/nf4/nf4 | +0.40 | [-0.20, +1.21] |
| 3.87 GB | 5 | nf4/nf4/fp16 | nf4/nf4/fp16 | 0.00 | [0.00, 0.00] |
| 3.90 GB | 6 | nf4/nf4/fp16 | nf4/nf4/fp16 | 0.00 | [0.00, 0.00] |
| 4.46 GB | 7 | nf4/nf4/fp16 | nf4/nf4/fp16 | 0.00 | [0.00, 0.00] |
| 4.49 GB | 8 | nf4/nf4/fp16 | nf4/nf4/fp16 | 0.00 | [0.00, 0.00] |

The one negative: at the 4.49 GB cap with target `darkness` / `dark-2`,
degraded selection chose all-FP16 while clean selection kept the cheaper
NF4-vision candidate, giving Delta = -0.20 pp [-0.99, +0.40].

## Two regimes

Reporting "Delta is about zero" alone would overstate the result. Selection
stability differs sharply across caps. Modal frequency is the fraction of 500
cluster-bootstrap resamples in which the winner is the modal candidate; ranges
below span clean and degraded selection across all four severities.

| Cap | Eligible | Selected | Modal frequency |
| --- | --- | --- | --- |
| 1.59 GB | 2 | nf4/fp16/nf4 | 66% |
| 2.15 GB | 3 | nf4/fp16/nf4 | 51-79% |
| 2.18 GB | 4 | nf4/fp16/nf4 | 51-79% |
| **3.87 GB** | 5 | **nf4/nf4/fp16** | **98.6-100%** |
| **3.90 GB** | 6 | **nf4/nf4/fp16** | **98.6-100%** |
| 4.46 GB | 7 | nf4/nf4/fp16 | 56-90% |
| 4.49 GB | 8 | nf4/nf4/fp16 | 43-90% |

At 3.87 and 3.90 GB exactly one FP16-backbone candidate is affordable.
Selection finds it in 98.6-100% of resamples under clean selection, degraded
selection, and all three mixtures, and Delta is exactly zero. This is the only
regime that supports the strong reading: the choice is decisive, and it is the
same choice regardless of which images informed it.

Elsewhere the eligible candidates are statistically tied. Below 2.18 GB the
backbone cannot be FP16, so selection reduces to choosing vision and connector
bits, which barely matter. Above 4.46 GB several FP16-backbone candidates are
affordable at once and differ by 0.1 pp. In both bands Delta is near zero
because the choice is inconsequential, not because it transfers. Under dark-2
at the 4.49 GB cap the modal frequency is 43.4%, which is no decision at all.

## Honest limitations

- **The severities were too mild.** 0.68 pp of total movement, with darkness
  scoring above clean, leaves almost no room for configuration choice to
  interact with the shift. A third, harsher severity per corruption is
  configured (`configs/m2/celeba-corruptions-v2.json`) but was not run: it
  requires a model-blind answerability review first. This is the single biggest
  threat to the study's informativeness.
- **Within-cap equivalence.** At five of seven caps a null cannot distinguish
  "the choice transfers" from "there was no real choice."
- **The connector is one module.** A null there cannot separate "precision does
  not matter" from "this lever is too small."
- **Two levels only.** FP16/NF4 gives eight budget points, and which caps matter
  is decided almost entirely by whether the backbone fits in FP16.
- **One domain.** POPE-COCO was prepared and validated but not evaluated.

## Reproducing

```
python -m mpvs.cli m4-analyze \
  --cache <prediction-cache-dir> \
  --audit-summary <audit-summary.json> \
  --target-kind gaussian_blur --target-severity-id blur-2 \
  --output results/analysis-blur-2.json
```

`--target-kind` takes the corruption kind as recorded in the cache
(`darkness`, `gaussian_blur`), not the severity prefix. Reports for all four
accepted severities are in `results/`.

The prediction cache itself is not tracked: it is large, and CelebA is under a
research-use agreement. The analysis reports contain aggregates only.
