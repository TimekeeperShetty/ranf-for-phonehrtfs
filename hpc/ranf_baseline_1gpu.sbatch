#!/bin/bash
# One GPU job for the whole RANF baseline, inside Singularity: preprocessing (stages 1-2),
# pretraining (3), adaptation (4), evaluation (5), then the two learning-free baselines
# on the same 20 test subjects.
#
# Submit from a login node (run make_sonicom_links.sh there first):
#   sbatch /home/axs10538/ranf_hpc/ranf_baseline_1gpu.sbatch
#   sbatch --export=ALL,SP_LEVEL=5 /home/axs10538/ranf_hpc/ranf_baseline_1gpu.sbatch   # other sparsity
#   sbatch --export=ALL,SP_LEVEL=24 /home/axs10538/ranf_hpc/ranf_baseline_1gpu.sbatch  # horizontal circle + KEMAR
#SBATCH --job-name=ranf_baseline_1gpu
#SBATCH --account=torch_pr_1003_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/axs10538/logs/ranf_baseline_1gpu-%j.out
#SBATCH --error=/scratch/axs10538/logs/ranf_baseline_1gpu-%j.err

set -euo pipefail
SP_LEVEL=${SP_LEVEL:-19}   # 3 | 5 | 13 | 19 | 24 | 100; 13 = our frontal arc, 24 = horizontal circle + KEMAR
HPC_DIR=/home/axs10538/ranf_hpc
source "$HPC_DIR/config.sh"

nvidia-smi || true

# Confirm all 200 subject links exist (instant if make_sonicom_links.sh already ran on the login node)
bash "$HPC_DIR/make_sonicom_links.sh"

srun singularity exec --nv --fakeroot "${SING_BINDS[@]}" --overlay "$OVERLAY":ro "$SIF" \
    /bin/bash -c "
set -euo pipefail
# RANF: stages 1-5
bash $HPC_DIR/run_ranf.sh ranf $SP_LEVEL 1 5
# Learning-free baselines (reuse the stage 1-2 outputs; a few minutes, no GPU needed)
for method in nearest_neighbor hrtf_selection; do
    bash $HPC_DIR/run_ranf.sh \$method $SP_LEVEL 2 3
done
"
