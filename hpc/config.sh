# Shared settings for running RANF on NYU HPC (Torch). Every other script sources this file,
# so paths only ever need to change here.

NETID=axs10538

REPO=/home/$NETID/RANF/ranf-hrtf                # git clone of ranf-hrtf v1.0.0 (branch ranf-for-phonehrtfs)
HPC_DIR=/home/$NETID/ranf_hpc                   # these scripts; kept outside the repo on purpose
SONICOM_SRC=/scratch/$NETID/datasets/sonicom    # the real SONICOM download; never modified

# Number of SONICOM subjects to use. RANF v1.0.0 hard-codes 200 (P0001-P0200);
# using all ~432 needs code changes first (see README).
N_SUBJECTS=200

WORK=/scratch/$NETID/ranf                       # everything RANF writes goes under here
LINKS=$WORK/sonicom_$N_SUBJECTS                 # symlink folder -> RANF's `original_path`
PREP=$WORK/preprocessed_$N_SUBJECTS             # RANF's `preprocessed_dataset_path`
EXP_BASE=$WORK/exp_$N_SUBJECTS                  # checkpoints and logs, one folder per method/sparsity
LOGS=/scratch/$NETID/logs                       # SLURM .out/.err files (also hard-coded in the .sbatch header)

# KEMAR, added as an extra test listener (subject index 200) for the horizontal-circle level 24.
# Same file as the VBAP comparison uses (SONICOM grid, 793 directions, 48 kHz); copy it here before stage 1.
KEMAR_SOFA=$WORK/kemar/KEMAR_FreeFieldComp_48kHz.sofa

# Singularity: exactly the instrument-classifier setup (its overlay provides /ext3/env.sh);
# only the conda env is new. The CUDA 12.1 image matches torch 2.2.2.
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/$NETID/overlay-15GB-500K-mir.ext3
ENV_PREFIX=/scratch/$NETID/$NETID/envs/ranf      # conda env (Python 3.10, RANF requirements.txt)
SING_BINDS=(--bind /home:/home --bind /scratch:/scratch)

VALID_SIZE=19                                   # RANF defaults: 161 train (minus P0079), 19 valid, 20 test
TEST_SIZE=20

# Call inside the container only (the overlay is mounted at /ext3).
activate_env() {
    if [ ! -f /ext3/env.sh ]; then
        echo "/ext3/env.sh not found: run this inside singularity with $OVERLAY (see README)." >&2
        return 1
    fi
    # conda's activate scripts trip over `set -u`, so relax it just for this call
    set +u
    source /ext3/env.sh
    conda activate "$ENV_PREFIX" 2>/dev/null || true
    set -u
    # Same trick as the instrument-classifier steps: put the env first on PATH so its python
    # wins even when `conda activate` does not take effect inside the container.
    export PATH="$ENV_PREFIX/bin:$PATH"
    export PYTHONNOUSERSITE=1                   # ignore packages in ~/.local
    if [ "$(command -v python)" != "$ENV_PREFIX/bin/python" ]; then
        echo "Expected python from $ENV_PREFIX/bin but got $(command -v python)" >&2
        return 1
    fi
}

require_200_subjects() {
    if [ "$N_SUBJECTS" != 200 ]; then
        echo "N_SUBJECTS=$N_SUBJECTS, but RANF v1.0.0 only supports 200 subjects without code changes." >&2
        return 1
    fi
}
