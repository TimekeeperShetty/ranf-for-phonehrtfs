# Running RANF on the NYU HPC (Torch)

These are the scripts I used to run every experiment in this repository on the NYU HPC. MERL's own
`run_example.sh` and `run_learningfree_methods.sh` (in the repository root) are left unchanged and only contain
placeholder paths. These scripts do the same steps with the real paths filled in, inside a Singularity container,
as SLURM jobs.

They are copied here exactly as they were run. On the HPC they live in `/home/axs10538/ranf_hpc/`, and the
repository clone is at `/home/axs10538/RANF/ranf-hrtf`. To use them under a different account, change `NETID`
and the paths in `config.sh`, plus the `#SBATCH` account/output lines and `HPC_DIR` in `ranf_baseline_1gpu.sbatch`.

| File | What it does |
|---|---|
| `config.sh` | All paths and settings (data, outputs, container, conda env, split sizes). Every other script sources it. |
| `download_sonicom.sh` | Downloads the SONICOM `FreeFieldCompMinPhase_48kHz` SOFA files into the folder layout RANF expects. `bash download_sonicom.sh DEST FIRST LAST` |
| `make_sonicom_links.sh` | Builds a folder of symlinks to subjects P0001–P0200 (RANF's `original_path`). It also fixes the P0051 file-name problem without changing the download. |
| `run_ranf.sh` | Runs one method at one sparsity level: `run_ranf.sh METHOD SP_LEVEL [STAGE] [STOP_STAGE]`. METHOD is `ranf`, `nfcbc`, `nflora`, `nearest_neighbor` or `hrtf_selection`; SP_LEVEL is 3, 5, 13, 19 or 100. |
| `ranf_baseline_1gpu.sbatch` | One SLURM GPU job: RANF stages 1–5, then the nearest-neighbour and HRTF-selection baselines on the same test subjects. |

`run_ranf.sh` differs from MERL's scripts in three ways:

- Stage 1 (feature extraction) and the stage-2 retrieval distances are skipped if they already exist, so several
  methods can share them.
- It sets the data-loader workers to (CPUs − 1). MERL's config uses 1 worker, which leaves the GPU mostly idle,
  and the HPC cancels jobs with low GPU use. Each sample's randomness is seeded by its index, so results do not
  change.
- It checks that a GPU is present before stages 3–5.

## Environment

- Container image: `/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif`
- Overlay (provides Miniforge and `/ext3/env.sh`): `/scratch/axs10538/overlay-15GB-500K-mir.ext3`
- Conda env: `/scratch/axs10538/axs10538/envs/ranf` (Python 3.10, `pip install -r requirements.txt`)

`conda activate` does not always take effect inside the container, so `activate_env` in `config.sh` also puts the
env's `bin/` first on `PATH` and checks that the right `python` is used.

## Running

```bash
# Login node, once:
bash download_sonicom.sh /scratch/axs10538/datasets/sonicom 1 200
bash /home/axs10538/ranf_hpc/make_sonicom_links.sh          # expect "All 200 subjects linked."

# Paper baseline (19 directions, full sphere):
sbatch /home/axs10538/ranf_hpc/ranf_baseline_1gpu.sbatch

# Frontal arc (13 measured directions at 0° elevation):
sbatch --export=ALL,SP_LEVEL=13 /home/axs10538/ranf_hpc/ranf_baseline_1gpu.sbatch
```

To run single stages interactively, start a shell in the container on a GPU node and call `run_ranf.sh` directly,
for example `bash /home/axs10538/ranf_hpc/run_ranf.sh ranf 13 3 5`:

```bash
singularity exec --nv --fakeroot --bind /home:/home --bind /scratch:/scratch \
  --overlay /scratch/axs10538/overlay-15GB-500K-mir.ext3:ro \
  /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  /bin/bash -lc "source /ext3/env.sh; exec bash"
```

## Where outputs go

- `/scratch/axs10538/logs/ranf_baseline_1gpu-<jobid>.out` / `.err`: SLURM output.
- `/scratch/axs10538/ranf/sonicom_200/`: symlinks (a few KB).
- `/scratch/axs10538/ranf/preprocessed_200/`: RANF's copy of the 200 SOFA files, extracted features and retrieval
  distances per sparsity level.
- `/scratch/axs10538/ranf/exp_200/<method>_splevel<NNN>/`: `config.yaml`, `best.ckpt`, `adaptation.ckpt`,
  `log/exp.log` (training), `log/adaptation/adaptation.log`, `log/eval/eval.log` (per-subject metrics),
  `log/eval/summary.txt`. The configs, logs and summaries are copied into `results/` in this repository.
