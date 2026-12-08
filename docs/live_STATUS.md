# Current status

Updated: 2026-12-07.

## Completed

- Read the current proposal's Final tab.
- Created the research context, shared agent instructions, implementation plan, and draft protocol.
- Added a dependency-free environment inventory script.
- Published the repository to its GitHub remote.
- Completed the M1 CUDA/NF4 audit for all eight distinct component allocations
  on a Tesla T4; the machine-readable summary reports acceptance.

## Not completed

- Real-data POPE-COCO/CelebA schema and access validation.
- Real-data split generation, balance review, and leakage validation.
- Pilot selection of corruption severities, split sizes, and final memory caps.
- Inference/evaluation implementation.
- Experimental results or report figures.

## Current milestone

M2 — data and corruption pipeline (implementation complete on synthetic fixtures;
real-data validation pending).

## Next task

Gauri should validate the M2 loaders against authorized POPE-COCO and CelebA
files, record source schemas/checksums/counts, propose explicit dataset choices,
and run the group-leakage, determinism, balance, and pilot-answerability checks.
Do not freeze severities or split sizes from synthetic fixtures.

## 2026-10-28 — Gauri M2 real-data validation, Phase A

- Followed Kaushal's M2 handoff runbook. Full report:
  [M2_REAL_DATA_VALIDATION.md](M2_REAL_DATA_VALIDATION.md).
- POPE-COCO (validated on real data): downloaded the three official POPE COCO
  files and the 500 referenced COCO val2014 images. All variants have 3000
  questions, 500 images, 1500/1500 yes/no, 6 questions per image, no duplicate
  IDs or missing images; the loader defaults matched the schema with no code
  change. Normalization is deterministic.
- CelebA (annotations validated on real data, images not downloaded): the
  official attribute and identity files match the published MD5 values; 202,599
  images, 40 attributes, 10,177 identities, every image has an identity. 615
  identities have mixed Male labels (dataset label noise).
- Trial splits (placeholder seed 590) on POPE adversarial and CelebA
  Eyeglasses: zero leakage, byte-identical on rerun. Trial POPE pilot
  corruptions: 420 variants, completeness valid, 0 pixel mismatches across two
  renders.
- Added `scripts/m2_pilot_review.py`, which renders pilot variants, checks pixel
  determinism, and writes a local review page that exports decisions for
  `m2-validate-answerability`.
- Proposed (awaiting team): POPE `adversarial`; CelebA Eyeglasses /
  Wearing_Hat / Smiling; a per-attribute, identity-capped balanced sampling
  rule; split sizes and seed. Nothing is frozen.
- Not done: CelebA image download, final manifests (Phase B), human
  answerability review (Phase C).
- Next: the team decides the items in section 5 of the report; then implement
  the approved CelebA sampling rule, create final manifests, and run the pilot
  answerability review.

## 2026-10-28 — Gauri M2 review: paired-variant completeness and duplicate-image leakage

- Reviewed `src/mpvs/splits.py` and `src/mpvs/corruptions.py` on `Kaushal-Commits`
  (`cb9feb6`). The existing 17 M2 tests passed. Two validation gaps were found
  with small synthetic probes:
  1. `validate_variant_inheritance` reported `valid: true` when some
     clean/darkness/blur variants were missing, which breaks paired evaluation.
  2. `validate_assigned_records` and `split_records` did not detect or prevent
     the same image bytes (same `source_image_sha256`) appearing under two image
     IDs or two CelebA identities in different splits.
- Fix 1: `validate_variant_inheritance(base, variants, specs=None)` now reports
  `missing_variants` (every base question must have every expected condition),
  `inconsistent_corruption_specs` (one kind/severity_id used with different
  values), and `undeclared_corruption_specs`. The `expand-variants` CLI passes
  the declared specs, so a condition dropped for every question is also caught.
- Fix 2: `split_records` merges groups that share a source-image checksum and
  assigns the merged unit as one indivisible group; the unit's ordering key is
  its smallest member group ID, so data without shared checksums keeps exactly
  the previous assignment. `validate_assigned_records` now reports
  `source_image_checksum_leakage`.
- Added 9 synthetic-fixture tests (`tests/test_corruptions.py`,
  `tests/test_splits.py`). Confirmed 8 of them fail on the previous code; the
  ninth checks that assignments are unchanged when no checksums are shared.
- Command: `PYTHONPATH=src python -m pytest -q` (Python 3.14 venv, macOS, CPU
  only) → 40 passed. Implemented and unit-tested on synthetic data only; not run
  on real POPE-COCO/CelebA files.
- Not changed (open for team discussion): `CorruptionSpec.signature` differs for
  `2` vs `2.0` and accepts `True`; Gaussian blur radius is in pixels, so one
  radius is relatively stronger on CelebA (~178 px wide) than COCO (~640 px).
- Next: run the split/leakage/completeness checks on the real manifests once the
  authorized POPE-COCO and CelebA files are available.

## 2026-10-28 — M2 Python processing architecture

- Added strict normalized record contracts for POPE-COCO and CelebA. POPE
  requires an explicit sampling variant and configurable verified source-field
  names; CelebA requires official-style identity/attribute files and explicit
  attribute questions.
- Added source-image existence/SHA-256 verification, canonical JSONL encoding,
  atomic writes, and immutable manifests that permit identical reruns but reject
  replacement with different content. Normalization and variant sidecars bind
  outputs to source annotation/base-manifest hashes and explicit settings.
- Added deterministic group splitting from a recorded seed. POPE groups by
  original image and CelebA by identity; the validation report includes
  duplicate questions, original-image leakage, identity leakage, achieved
  group/record counts, and yes/no balance.
- Added deterministic Pillow darkness and Gaussian-blur transforms, explicit
  corruption specifications, split/group-preserving variant expansion, and a
  model-independent corrupted-pilot answerability decision contract.
- Added CLI commands for normalization, splitting, leakage validation, variant
  expansion, and answerability validation. Added `docs/M2_PIPELINE.md` as the
  real-data validation handoff.
- Validation: `conda run -n mpvs-m1 python -m pytest -q` passed 31 synthetic/unit
  tests; Python compilation, CLI help, and Git whitespace checks passed. This is
  implemented and synthetic-unit-tested, not real-data validated. No POPE-COCO
  or CelebA source file was accessed and no severity was selected.

## 2026-10-28 — CUDA NF4 audit implementation

- Implemented a CUDA-only fresh-checkpoint candidate loader using the Transformers 4.52.4 bitsandbytes path. Candidate policy is NF4 storage, FP16 compute, uint8 quantized storage, no double quantization, explicit FP16 component-root exclusions, and an explicit FP16 `lm_head` exception.
- Expanded the module audit to record linear/source classes, stored dtype, quantization type/state, compute dtype, double-quantization state, quantized storage dtype, known exceptions, mismatched modules, and unclassified quantized modules. Requested loader settings do not count as validation; `matches_request` comes from the realized modules.
- Expanded memory accounting to include unique tensor storage reachable from bitsandbytes parameter `quant_state` metadata without double-counting parameter or buffer storage.
- Added isolated grid summarization: successful inference candidates are deduplicated by effective signature, sorted by measured total weight storage, and used to enumerate caps admitting at least two distinct configurations.
- Reworked `notebooks/m1_colab_cuda_nf4.ipynb` to install the project, run FP16/uniform-NF4/language-NF4 as the feasibility gate, run all eight candidates in fresh subprocesses, preserve failure JSON, summarize M1 acceptance, and download a zip of the ignored artifacts.
- Validation on the Mac development environment: `conda run -n mpvs-m1 python -m pytest -q` passed 14 tests; notebook JSON, Python compilation, wheel construction, unsupported-candidate JSON, and Git whitespace checks passed. This is implemented and unit-tested, not GPU-tested. M1 acceptance remains unmet until the T4 outputs confirm at least two distinct feasible candidates at a measured cap.
- First revised-notebook attempt on a T4 checked out the still-published commit `8d9fee5` and stopped at `pip install -e .` because that revision predates the uncommitted `pyproject.toml` and M1 implementation. This was a publication/infrastructure failure and produced no NF4 evidence. The clone cell now fails early with a clear stale-branch diagnostic when required project files are absent.

## 2026-10-22 — Gauri CUDA smoke-test contribution (historical; superseded below)

- Created the earlier smoke-test notebook on `Gauri-Commits`, branched from `main`.
- The notebook checks for an L4, clones this branch, installs CUDA-side Python dependencies including bitsandbytes while retaining Colab's CUDA-enabled PyTorch, runs `scripts/preflight.py`, loads the pinned FP16 checkpoint, runs one synthetic inference, and records separate peak allocated/reserved GPU memory for loading and generation.
- The notebook does not construct an NF4 model or claim GPU validation. It must be run on a Colab L4 after the branch is published; no Colab/GPU run has been performed yet.
- Next: publish `Gauri-Commits`, run the notebook on an L4, and retain the generated preflight and smoke-test JSON artifacts outside tracked files.

## M0 prerequisite and M1 Mac slice (2026-10-16)

- Added `docs/M1_MAC_FINDINGS.md` as the consolidated environment, implementation, findings, limitations, command, code-reference, and CUDA-handoff document.
- Created the `mpvs-m1` Conda environment with Python 3.11.17. Added tested direct dependency pins in `environment-macos.yml` and the complete installed inventory in `requirements-macos-lock.txt`; `pip check` reports no broken requirements.
- Resolved `HuggingFaceTB/SmolVLM2-2.2B-Instruct` and its processor to revision `482adb537c021c86670beed01cd58990d01e72e4`. Downloaded the checkpoint into the ignored Hugging Face cache.
- Implemented the model adapter, stable eight-candidate grid, verified component classification, per-module dtype/quantization inventory, effective signatures, unique-storage accounting, atomic JSON output, and explicit NF4 rejection until the CUDA implementation is audited.
- Ran `PYTHONPATH=src conda run -n mpvs-m1 python -m pytest -q`: 7 tests passed. Coverage includes candidate IDs, path boundaries, requested-versus-actual coverage, signatures, unsupported NF4 reporting, shared-storage handling, buffers, and unclassified parameters.
- Ran `conda run -n mpvs-m1 python scripts/preflight.py --output artifacts/preflight-macos-m1.json`: required Mac packages are present; CUDA, NVIDIA GPU, and bitsandbytes are absent.
- Loaded the full FP16 checkpoint on CPU and audited `model.vision_model`, `model.connector`, `model.text_model`, and `lm_head`. Measured unique FP16 parameter plus persistent-buffer storage is 4,493,569,888 bytes. This is implemented and CPU load-tested, not GPU-tested.
- Synthetic inference is not validated on this Mac. Transformers 5.20.1 failed image-token merging and was replaced with 4.52.4. A CPU attempt exposed an FP16 NNPack dtype/backend limitation; after input-dtype correction, the long CPU attempt produced no successful audit replacement. PyTorch reports `mps_built=True` and `mps_available=False`. Do not count this as inference success.
- NF4 construction, real quantization metadata measurement, effective-candidate deduplication, common-cap feasibility, and successful per-candidate inference remain unimplemented/unvalidated. M1 acceptance is not met.

Commands also run: `conda create -n mpvs-m1 python=3.11 pip -y`; dependency installs captured in `environment-macos.yml`; Hugging Face model-info/config queries; `conda run -n mpvs-m1 python -m pip check`; candidate CLI and structured failure-path checks. No dataset, training, calibration, main experiment, or test-set evaluation was run.

## 2026-10-27 — Gauri midterm M0–M2 progress document

- Added `docs/MIDTERM_M0_M2.md`, scoped to M0–M2 as agreed by the team: environment setup (Mac dev environment from `Kaushal-Commits`, Colab L4 environment from this branch), a proposed end-to-end flowchart and M1 audit-gate flowchart, the questions M1 validation will answer and how each outcome changes the plan, the proposed M2 data/corruption pipeline with the leakage and determinism checks to be written, and a risk table covering compute, Colab limits, library compatibility, data access, and schedule.
- Every figure is labelled measured, implemented-not-run, estimated, or proposed. The per-config memory table is the design lead's estimate from `docs/PROJECT_DEEP_DIVE.md`; only the FP16 total (4,493,569,888 bytes) is measured (Kaushal, Mac CPU load).
- Documentation only. No code, model download, GPU run, dataset access, or experiment was performed. The Colab notebook has still not been run.
- Next: run the earlier smoke-test notebook on an L4 and record its measurements here; then write the M2 synthetic-fixture leakage tests.

## 2026-10-27 — Gauri first GPU run: FP16 smoke test on Colab T4

- Changed the notebook to accept a free-tier T4 as well as an L4 (`aafd02c`) and tag artifact names by GPU.
- First T4 attempt failed at `AutoProcessor.from_pretrained`: `ImportError: Package num2words is required to run SmolVLM processor`. Added `num2words` to the install list and version record (`8b55db6`).
- Second attempt, run from commit `8b55db6` via Colab Runtime → Run all on a Tesla T4: succeeded. Environment: Python 3.13, PyTorch 2.11.0+cu130 (CUDA 13.0), Transformers 4.52.4, Accelerate 1.15.0, bitsandbytes 0.50.2, Pillow 11.3.0, sentencepiece 0.2.2, num2words 0.5.14.
- Measured: FP16 parameters confirmed; load 143.1 s including download; peak allocated/reserved after load 4,504,592,896 / 4,735,369,216 B; one synthetic 384×384 inference (greedy, 4 new tokens) 3.92 s first call; peak allocated/reserved during inference 4,932,262,912 / 5,322,571,776 B; answer `Yes.`.
- Status: FP16 load and synthetic inference are **GPU-tested** on a T4. NF4 construction, quantization audit, real-image memory, per-answer runtime, and accuracy are not tested. Artifact JSON kept outside tracked files (Colab session storage).
- Results added to `docs/MIDTERM_M0_M2.md` §2.1.
- Next: implement selective NF4 replacement and run the component audit on the same Colab GPU; write the M2 synthetic-fixture leakage tests.

## 2026-10-29 — Repository consolidation and post-audit review

- Fast-forwarded `main` to the branch containing the completed M1 CUDA audit and
  the M2 pipeline, then merged the deep-dive analysis branch. `main` now holds
  all M0-M2 work in one history.
- Reviewed `splits.py`, `corruptions.py`, `records.py`, `memory.py`, and
  `quantization.py`. Split grouping is correct by construction: `group_id`
  resolves to the CelebA identity and the POPE original image, and the
  checksum union-find assigns the lexicographically smallest member as the
  representative, so data without shared checksums keeps its prior assignment.
- Fixed one defect in `CorruptionSpec`: `value` was not normalized, so `2` and
  `2.0` hashed to different `signature` digests, and `True` was accepted as a
  blur radius because `bool` subclasses `int`. One transform could therefore
  hold three cache keys. `value` is now coerced to `float`, booleans are
  rejected, and two regression tests were added.
- Command: `PYTHONPATH=src python3 -m pytest -q` (Python 3.13.7, macOS, CPU) →
  **42 passed**. Implemented and unit-tested on synthetic data only.
- Revised [PROJECT_DEEP_DIVE.md](PROJECT_DEEP_DIVE.md) to replace the predicted
  memory table with the measured T4 values. The earlier derivation matched the
  measurements to within 0.09% on every candidate, so the storage model is
  validated. Added the measured cap thresholds, the additivity cross-check, and
  a code-review section.
- Corrected the compute estimate. The earlier 15-40 GPU-hour figure assumed
  0.3-1.0 s per answer with no measurement behind it; the audit's cold timings
  of 3.78-4.05 s imply up to about 106 GPU-hours. Steady-state throughput is now
  the top open risk and the pilot's first measurement.
- Recorded four new open decisions in [DECISIONS.md](DECISIONS.md): double
  quantization, blur severity units, which caps are primary, and throughput.
  The blur-radius issue is a cross-domain comparability confound, since one
  Pillow radius is far stronger on a ~178 px CelebA crop than on a ~640 px COCO
  image.
- Removed personal names, email addresses, and Git publication instructions from
  the tracked documentation, including `docs/GIT_WORKFLOW.md`. Responsibilities
  are now recorded by project role. Fixed the stale `docs/STATUS.md` references
  in `AGENTS.md` and `CLAUDE.md` to point at this file.
- Not done: no dataset download, no CelebA images, no pilot, no inference run,
  no severity or cap frozen, no accuracy measurement of any kind.
- Next: freeze double quantization and blur severity units, then run the M3
  pilot to measure steady-state throughput before committing to the full sweep.

## 2026-10-29 — Midterm rewrite and repository cleanup

- Rewrote [MIDTERM_M0_M2.md](MIDTERM_M0_M2.md). It was written on 2026-10-27,
  before the audit completed, so its central section predicted what M1 would
  show. That section now reports the measured results: 331/331 linear modules
  converted as requested (162 vision, 1 connector, 168 backbone), the measured
  per-candidate storage table, the exact additivity cross-check, the fully
  accounted metadata at 0.0625 bytes per quantized parameter, and the usable
  cap thresholds. Milestone states, the risk table, and next actions were
  updated; risks 1 and 2 are now resolved and throughput is the top open risk.
- Noted a reproducibility cross-check that had not been drawn out before: the
  standalone FP16 smoke test recorded 5,322,571,776 bytes peak reserved, which
  is exactly the 4.957 GiB the independent full audit later recorded for the
  FP16/FP16/FP16 candidate. Two separately written runs agree to the byte.
- Corrected [README.md](../README.md), which still described the repository as a
  scaffold with no measured results, and removed its reference to the deleted
  `docs/SOURCES.md`. Added the newer documents to its index.
- Repository cleanup: untracked `.vscode/settings.json` and added `.vscode/` to
  `.gitignore`; removed the superseded FP16 smoke-test notebook, which remains
  available on its own branch; renamed the audit notebook to
  `notebooks/m1_colab_cuda_nf4.ipynb`, dropping a personal name and a space from
  the filename, and repointed every reference.
- Deleted two stale local branches. One had been force-replaced upstream and the
  other was merged.
- Checked every local Markdown link across the repository: 0 broken.
- Command: `PYTHONPATH=src python3 -m pytest -q` → **42 passed**. Rebuilt both
  PDFs (deep dive 11 pages, midterm 9 pages) with no missing glyphs.
- Attribution note recorded for the team: the core implementation
  (`model.py`, `quantization.py`, `memory.py`, `cli.py`, `data/records.py`, and
  the majority of `splits.py` and `corruptions.py`), the CUDA audit, the M2
  pipeline, and the M2 test suite are the pipeline lead's work. The validation
  fixes and the real-data validation are the evaluation lead's. Both are
  required; neither can be dropped.
- Not done: still no dataset download beyond POPE, no CelebA images, no pilot,
  no inference on real data, no accuracy figure, nothing frozen.

## 2026-10-29 — Context and README brought up to date

- Updated [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md), which still described the
  architecture as undiscovered and the 8 GB assumption as unverified. Section 3
  now records the measured module roots and the 162/1/168 supported-linear
  counts; section 6 marks the verification and audit steps done; section 9
  records the measured 4.957 GiB peak for the largest configuration and the
  unmeasured throughput that decides affordability; section 11 is split into
  decisions resolved by measurement and decisions still open. Added a
  current-state pointer near the top and a note that the October 12 and 19
  proposal dates have passed.
- Rewrote [README.md](../README.md) around the current state. It now leads with
  the research question and the Δ definition, carries a milestone table, states
  plainly that there is no accuracy result, summarizes what M1 established with
  the measured storage table, lists validated hardware and software, and
  enumerates the four open decisions.
- Corrected a false claim written into the README during the rewrite: it
  referenced an `mpvs-data` entry point, which does not exist. `pyproject.toml`
  defines one console script, `mpvs`, and the data pipeline is reached through
  its `m2-*` subcommands. The README now lists the nine real subcommands as
  reported by `mpvs --help`.
- Command: `PYTHONPATH=src python3 -m pytest -q` → **42 passed**. All local
  Markdown links resolve; the tracked-file identity scan is clean.
- Not done: no dataset download beyond POPE, no CelebA images, no pilot, no
  inference on real data, no accuracy figure, nothing frozen.

## Handoff rule

Every coding session should append what changed, exact validation commands and outcomes, unresolved issues, and the next task. Do not mark GPU-tested or experiment-completed based on synthetic/unit tests.

## Scaffold validation (2026-10-05)

- Ran `python3 scripts/preflight.py --output artifacts/preflight.json` successfully in the preparation environment. It reports no available NVIDIA GPU and no installed PyTorch/Transformers/bitsandbytes packages. This environment is not the proposed experiment machine.
- Checked Python syntax, all local Markdown links, the eight unique requested precision tuples, the draft-run gate, and the shared Claude instruction import; all passed.
- Confirmed the repository snapshot omits student IDs.
- No model downloads, GPU inference, or scientific experiments were run.

## 2026-12-05 — Consolidated Colab execution notebook

- Added `notebooks/m3_m4_colab_runner.ipynb` as a Colab alternative to the
  SeaWulf execution scripts. It mounts Google Drive, clones/updates the selected
  branch, installs the pinned model-facing packages, runs the unit tests,
  verifies private images against the frozen manifest checksums, expands
  development/test variants, and persists prediction shards and run records in
  Drive so a disconnected runtime can resume.
- The default path is a small vertical slice: two candidates, one clean
  condition, one selected target condition, and a small number of whole
  development/test groups. Its M4 output is explicitly diagnostic and must not
  be reported as an experimental result.
- The complete eight-candidate M1 audit, full sweep, and full M4 analysis are
  available behind separate configuration flags. Bulk inference is disabled by
  default. The notebook requires a fresh eight-candidate audit in the current
  runtime before it permits the full sweep.
- Validation: notebook JSON loaded successfully; all 14 code cells compiled
  with `ast.parse`; `conda run -n mpvs-m1 python -m pytest -q` passed **108
  tests**; `git diff --check` passed.
- Hardened the private-repository clone cell after a Colab failure: it now
  rejects Markdown-formatted clone URLs, uses `GIT_ASKPASS` so a Colab secret
  never appears in the Git command or traceback, deletes the temporary helper,
  and stores a credential-free remote URL. Revalidation found no token pattern
  in project files.
- Not GPU-tested in this change. No model download, private-data verification,
  prediction generation, or accuracy analysis was run locally.
- Next: run the notebook's default vertical slice on Colab. Before enabling the
  bulk sweep, correct and test condition-specific M4 selection, equal
  clean/target/mixed budgets, repeated-cluster development bootstrapping,
  incomplete-coverage rejection, and the full cache/protocol signature.

## 2026-12-05 — Final M2-to-M4 Colab integration

- Added `notebooks/mpvs_final_colab.ipynb`. It consumes the frozen private M2
  manifests/corruption files from Drive, validates split leakage and every
  referenced image checksum, expands pilot/development/test variants, runs the
  disjoint pilot, and stores one resumable Drive cache per candidate.
- Corrected `m3-run --limit`: it now counts newly generated answers after cache
  skips, so repeated Colab chunks advance instead of rechecking one prefix.
  Real-image inference summaries now include peak allocated/reserved CUDA
  memory.
- Corrected M4 to require an explicit target corruption and severity, keep
  clean/target/mixed development budgets equal, preserve repeated development
  clusters in bootstrap samples, require identical non-empty target test
  variants, and reject incomplete candidate coverage.
- Replaced the first-word parser with versioned strict single-token parsing.
  Explanatory text is invalid and remains counted incorrect.
- The full-sweep notebook cell is disabled by default. Enabling it requires a
  current-runtime eight-candidate audit that exactly reproduces the accepted T4
  weight-byte reference. Final analysis also requires every candidate shard to
  contain the complete variant set and writes one report per accepted target
  condition.
- Validation: notebook JSON and all code cells parsed; `conda run -n mpvs-m1
  python -m pytest -q` passed **112 tests**; `git diff --check` passed. No new
  GPU run or bulk inference was performed by this code change.
- Prediction cache keys now also bind the source-image checksum, complete
  variant-manifest checksum, and preprocessing/runtime package signature.
  Remaining before claiming a fully frozen protocol: run the disjoint pilot to
  accept the prompt/parser and measured resource budget, then hash the final
  machine-readable protocol record.
- Follow-up verifier fix (2026-12-06): the current-runtime M1 reports store
  mismatched modules under `allocation_audit.components`, while
  `verify_against_t4.py` incorrectly fell back to calling `.get()` on the
  list-valued module audit. This crashed before writing `t4-reproduction.json`.
  The verifier now reads nested coverage correctly; two regression tests were
  added. Validation now passes **120 tests** plus `git diff --check`. Existing
  candidate audit JSON remains valid and does not need to be regenerated.

## M4 complete (2026-12-07)

The CelebA core sweep finished. All **44,080** answers exist (1,102 questions x
5 conditions x 8 candidates), identical variant sets across candidates, one
runtime signature, one manifest checksum, **zero invalid answers**, zero
missing cells. Full numbers and caveats: `docs/M4_RESULTS.md`; machine-readable
reports: `results/analysis-{dark-1,dark-2,blur-1,blur-2}.json`.

Headline: only the language backbone's precision matters (+1.96 pp FP16 over
NF4); vision and connector are free (-0.09 pp each). Delta never exceeds 0.40
pp across 28 selection contrasts and no interval excludes zero. The result is
strong only in the 3.87-3.90 GB band, where selection is 98.6-100% stable; at
the other five caps the candidates are statistically tied, so a null there
means the choice is inconsequential rather than transferable.

Commands run:

```
python -m mpvs.cli m4-analyze \
  --cache runs/prediction-cache/celeba-core-v1/full-v2 \
  --audit-summary runs/audit-summary.json \
  --target-kind {darkness,gaussian_blur} \
  --target-severity-id {dark-1,dark-2,blur-1,blur-2} \
  --output results/analysis-<severity>.json
```

Note that `--target-kind` is the corruption kind recorded in the cache
(`darkness`, `gaussian_blur`), not the severity prefix; passing `dark`/`blur`
yields an empty development budget and an immediate error.

Limitations, stated plainly: the chosen severities move accuracy only 0.68 pp
and both darkness levels score *above* clean, so the shift is too mild to
stress the selection. The deferred third severities
(`configs/m2/celeba-corruptions-v2.json`) still require a model-blind
answerability review before they can be scored. POPE-COCO remains prepared and
validated but not evaluated.

Next actionable task: run the model-blind answerability review for the deferred
severities, then rerun M3 for those conditions and re-analyse. That is the one
change that would make the null informative rather than merely true.
