# SeaWulf execution — M1 verification, M3 sweep, M4 analysis

Everything needed to run the mixed-precision experiment on Stony Brook's
SeaWulf A100 partitions.

**Paths resolve to the submitting user's scratch.** Every script defaults to
`/gpfs/scratch/$USER`; set `SCRATCH_ROOT` to relocate. The Slurm log paths use
Slurm's `%u` substitution, which Slurm expands but shell variables are not —
so `results/` must exist before `sbatch`.

- Working repository: `/gpfs/scratch/$USER/mixed-precision-visual-shift`
- All generated outputs: **`/gpfs/scratch/$USER/results`**
- Python environment: `results/venv`
- Staged checkpoint: `results/models/SmolVLM2-2.2B-Instruct`
- Prediction cache: `results/cache/<sweep-id>/<candidate>.jsonl` (one shard per candidate)
- Run artifacts: `results/mpvs_<stage>_<JOBID>/`

No measurements, manifests, logs, model downloads, environments or caches are
written outside `results/` intentionally.

## Private data

CelebA images and the frozen `celeba-core-v1` manifests are **not** in this
repository and must not be committed. Copy them to scratch yourself and point
the jobs at them:

~~~bash
export MPVS_VARIANTS=/gpfs/scratch/$USER/private/celeba-core-v1-variants.jsonl
export MPVS_IMAGE_ROOT=/gpfs/scratch/$USER/private/celeba/images
~~~

The CelebA research-use agreement still applies on the cluster. Keep the data
in your own scratch, do not world-read it, and do not copy it into the repo.

## 0. Log in and clone

~~~bash
ssh <your-netid>@milan.seawulf.stonybrook.edu

mkdir -p /gpfs/scratch/$USER/results
cd /gpfs/scratch/$USER
git clone https://github.com/Omkar38/mixed-precision-visual-shift.git
cd mixed-precision-visual-shift
~~~

If the repository is already there:

~~~bash
cd /gpfs/scratch/$USER/mixed-precision-visual-shift
git fetch origin && git switch main && git pull --ff-only origin main
~~~

## 1. Install packages (once, on the login node)

~~~bash
bash seawulf/setup.sh 2>&1 | tee /gpfs/scratch/$USER/results/mpvs_setup.log
~~~

Uses `python/3.12.0`: Milan's `python/3.11.2` is built without the `ssl`
module, so pip cannot reach PyPI under it. If you change the Python module,
change it in `setup.sh` **and** every `.slurm` file, or the venv will not match
the job.

Transformers is pinned at **4.52.4**, because 5.x fails SmolVLM image-token
merging. bitsandbytes is pinned at **0.50.2**, the version used for the
accepted T4 audit — a different version can change the NF4 metadata layout and
therefore every measured memory cap.

## 2. Stage the checkpoint before submitting anything

~~~bash
bash seawulf/stage_model.sh 2>&1 | tee /gpfs/scratch/$USER/results/mpvs_model_download.log
~~~

About 4.5 GB, pinned to revision `482adb53…`. The GPU jobs run with
`HF_HUB_OFFLINE=1` and will not reach the network, so this must succeed first.

## 3. Verify M1 reproduces on A100 (do this before any evaluation)

~~~bash
module load slurm
sinfo -p a100
sbatch seawulf/m1_audit_a100.slurm
~~~

Rebuilds all eight candidates on the A100 and compares their measured weight
storage against the accepted T4 audit in `seawulf/t4_reference.json`.

NF4 is data-free, so weight storage is a deterministic function of the
checkpoint and the quantizer policy. **It must not depend on the GPU.** If any
byte count differs, something in the environment changed the quantization and
the frozen memory caps are no longer the audited ones — stop and investigate
rather than re-freezing caps from the new numbers.

Expected: `OK: all 8 candidates reproduced the audited byte counts exactly.`

## 4. Measure throughput (the number that sizes everything)

~~~bash
export MPVS_VARIANTS=... MPVS_IMAGE_ROOT=...
sbatch seawulf/m3_pilot_a100.slurm
~~~

Runs ~240 answers on one candidate and prints measured seconds-per-answer plus
the projected cost of the full sweep. The only figure available before this is
a cold first call of 3.78–4.05 s from the T4 audit, which includes warm-up and
is **not** a throughput number. At 4 s the full design is ~106 GPU-hours; at
1 s it is ~26. Until this job runs, nobody knows which.

Set `--time` in `m3_sweep_a100.slurm` from the per-candidate hours it reports.

## 5. Run the sweep

~~~bash
sbatch seawulf/m3_sweep_a100.slurm
squeue -u "$USER"
~~~

An 8-task array, one candidate per task. Each task writes **its own cache
shard**, because eight nodes appending to one file on GPFS can interleave
writes and corrupt lines. The analysis step reads the whole directory.

**The sweep is resumable.** If a task hits its walltime, resubmit the same
array: cached answers are skipped and only the remainder runs. That is why a
killed job costs minutes, not hours.

To rerun only some tasks:

~~~bash
sbatch --array=2,5 seawulf/m3_sweep_a100.slurm
~~~

Add mail after submitting, which keeps a personal address out of tracked files:

~~~bash
scontrol update JobId=<id> MailType=END,FAIL MailUser=<your address>
~~~

## 6. Analyse

~~~bash
export MPVS_AUDIT_SUMMARY=/gpfs/scratch/$USER/results/mpvs_m1_audit_<JOBID>/m1-audit-a100-summary.json
bash seawulf/m4_analyze.sh
~~~

CPU only, so it runs on the login node. Produces, per cap:

- clean / target / mixed-25 / mixed-50 / mixed-75 selections, chosen on
  **development rows only**
- Δ in percentage points on the same degraded test rows
- a paired cluster bootstrap interval, resampling whole identities
- selection stability: how often each candidate wins under development
  resampling
- per-candidate test scores including the invalid-answer rate

Default caps are `2178324832` (4 candidates) and `3902666464` (6 candidates).
The smallest feasible cap is excluded on purpose: its two candidates differ
only in the connector, which is 0.9% of the weights.

## Checking progress

~~~bash
squeue -u "$USER"
squeue -j <JOBID> --start
cat /gpfs/scratch/$USER/results/cache/celeba-core-v1/*.jsonl | wc -l
tail -n 50 /gpfs/scratch/$USER/results/mpvs_m3_sweep_<ARRAYJOBID>_<TASK>.out
~~~

The cache line count is the real progress indicator: it is the number of
answers permanently recorded.

## Order of operations

| Step | Script | GPU | Why it must come first |
|---|---|---|---|
| 1 | `setup.sh` | no | the venv must match every job |
| 2 | `stage_model.sh` | no | compute nodes run offline |
| 3 | `m1_audit_a100.slurm` | yes | caps are invalid if storage does not reproduce |
| 4 | `m3_pilot_a100.slurm` | yes | throughput sizes the sweep walltime |
| 5 | `m3_sweep_a100.slurm` | yes | the main run |
| 6 | `m4_analyze.sh` | no | needs a complete, paired cache |

## Limitations

The sweep measures accuracy under the frozen `celeba-core-v1` severities on one
model at one pinned revision. It does not cover POPE-COCO, which needs its own
answerability pilot because image resolution and question content differ.
Results are specific to the tested model, attributes, and severities.

A Δ near zero is a valid outcome. Report the interval width alongside it: a
null with a tight interval rules out an effect, while a null with a wide one
only means the study could not detect one.
