#!/usr/bin/env bash
# Our version of MERL's run_example.sh and run_learningfree_methods.sh, with NYU HPC paths
# filled in. MERL's scripts are left unchanged.
#
# Usage: bash run_ranf.sh METHOD SP_LEVEL [STAGE] [STOP_STAGE]
#   METHOD    ranf | nfcbc | nflora            (neural fields: stages 1-5)
#             nearest_neighbor | hrtf_selection (learning-free baselines: stages 1-3)
#   SP_LEVEL  number of measured directions: 3 | 5 | 19 | 100 (full sphere)
#             or 13 (frontal arc at 0° elevation, -90..+90° every 15°)
#             or 24 (full horizontal circle at 0° elevation, 0..345° every 15°)
#
#   WITH_KEMAR=1 (default for SP_LEVEL=24, else 0) adds KEMAR ($KEMAR_SOFA) as an extra test listener
#   next to the 20 SONICOM test subjects. Features, distances and outputs then go to separate *_kemar
#   folders, and stage 5 / the baselines keep their predictions (--save_results).
#
#   Stage 1  copy SOFA files + extract spectra/ILD/ITD     (once for all methods; skipped if done)
#   Stage 2  split subjects, retrieval distances, config   (once per method/sparsity)
#   Stage 3  neural fields: pretrain on training subjects  (needs the GPU)
#            learning-free: predict + evaluate
#   Stage 4  adapt LoRA weights to each test subject       (needs the GPU)
#   Stage 5  predict unmeasured directions + evaluate      (needs the GPU)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
require_200_subjects

METHOD=${1:?"usage: run_ranf.sh METHOD SP_LEVEL [STAGE] [STOP_STAGE]"}
SP_LEVEL=${2:?"usage: run_ranf.sh METHOD SP_LEVEL [STAGE] [STOP_STAGE]"}
STAGE=${3:-1}
STOP_STAGE=${4:-5}

case $SP_LEVEL in
    3|5|13|19|24|100) ;;
    *) echo "SP_LEVEL must be 3, 5, 13, 19, 24 or 100 (got $SP_LEVEL)" >&2; exit 1 ;;
esac
if [ "$SP_LEVEL" = 24 ]; then WITH_KEMAR=${WITH_KEMAR:-1}; else WITH_KEMAR=${WITH_KEMAR:-0}; fi
case $METHOD in
    ranf|nfcbc|nflora) learning_free=0 ;;
    nearest_neighbor|hrtf_selection) learning_free=1 ;;
    *) echo "Unknown METHOD $METHOD" >&2; exit 1 ;;
esac

sp=$(printf "%03d" "$SP_LEVEL")
config_path="config_template/$METHOD"
sonicom_path="$PREP/sonicom"
if [ "$WITH_KEMAR" = 1 ]; then
    suffix=_kemar
    extra_args=(--extra_sofa "$KEMAR_SOFA")
    save_args=(--save_results)
else
    suffix=
    extra_args=()
    save_args=()
fi
npz_dir="npzs$suffix"
features="$sonicom_path/$npz_dir/features_and_locs_wo_azimuth_calibration.npz"
dump_dir="$PREP/sp_level_${sp}_no_azimuth_calibration$suffix"
exp_path="$EXP_BASE/${METHOD}_splevel${sp}$suffix"

cd "$REPO"   # `python -m ranf.*` and config_template/ are resolved from the repo root
activate_env
echo "[$(date)] $METHOD sp_level=$SP_LEVEL with_kemar=$WITH_KEMAR stages $STAGE-$STOP_STAGE on $(hostname) -> $exp_path"

run() { [ "$STAGE" -le "$1" ] && [ "$STOP_STAGE" -ge "$1" ]; }

if run 1; then
    echo "== Stage 1: features"
    if [ -s "$features" ]; then
        echo "   $features already exists, skipping"
    else
        if [ "$WITH_KEMAR" = 1 ] && [ ! -s "$KEMAR_SOFA" ]; then
            echo "WITH_KEMAR=1 but $KEMAR_SOFA does not exist (see config.sh)" >&2
            exit 1
        fi
        bash preprocess_sonicom.sh "$LINKS/" "$sonicom_path"
        python -m ranf.compute_spec_ild_itd_for_sonicom_datasets \
            "$sonicom_path/subjects" "$sonicom_path/$npz_dir" ${extra_args[@]+"${extra_args[@]}"}
    fi
fi

if run 2; then
    echo "== Stage 2: split + retrieval distances"
    mkdir -p "$dump_dir"
    # The distance matrices depend only on the sparsity level, so compute them once and share them
    # between methods (this also stops two jobs from rewriting the file while another reads it).
    if [ -s "$dump_dir/lsd_itdd_mats.npz" ]; then
        echo "   $dump_dir/lsd_itdd_mats.npz already exists, reusing"
    else
        python -m ranf.compute_distance_matrices_for_spec_itd \
            "$sonicom_path/$npz_dir" "$dump_dir" "$SP_LEVEL" "$TEST_SIZE" --skip_78
    fi
    python -m ranf.prepare_single_fold \
        "$dump_dir" "$config_path" "$exp_path" "$sonicom_path" "$SP_LEVEL" "$VALID_SIZE" "$TEST_SIZE" --skip_78 \
        --npz_dir "$npz_dir"
    # MERL's config loads data with 1 worker, which leaves the GPU mostly idle (and NYU cancels
    # low-utilisation GPU jobs). More workers only speeds up loading: each sample's randomness is
    # seeded by its index, so results are unchanged.
    workers=${NUM_WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-2} - 1 ))}
    python - "$exp_path/config.yaml" "$workers" <<'EOF'
import sys
from omegaconf import OmegaConf
path, n = sys.argv[1], max(1, int(sys.argv[2]))
config = OmegaConf.load(path)
# The learning-free baselines' configs have no data loaders, so only touch the sections that exist
for section in ("learning", "adaptation"):
    if section in config:
        config[section].num_workers = n
OmegaConf.save(config, path)
EOF
    echo "   wrote $exp_path/config.yaml (data-loader workers: $workers)"
fi

if [ "$learning_free" = 1 ]; then
    if run 3; then
        echo "== Stage 3: $METHOD predict + evaluate"
        python -m "ranf.evaluating_$METHOD" "$exp_path" ${save_args[@]+"${save_args[@]}"}
        python -m ranf.summarize_evaluation_result "$exp_path"
    fi
    exit 0
fi

if run 3 || run 4 || run 5; then
    python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NONE'); sys.exit(0 if ok else 1)" \
        || { echo "Stages 3-5 need a GPU. Submit with: sbatch $HPC_DIR/ranf_baseline_1gpu.sbatch" >&2; exit 1; }
fi

if run 3; then
    echo "== Stage 3: pretraining (log: $exp_path/log/exp.log)"
    python -m ranf.1_pretraining_neural_field "$exp_path"
fi

if run 4; then
    echo "== Stage 4: adaptation (log: $exp_path/log/adaptation/adaptation.log)"
    python -m ranf.2_adapting_neural_field "$exp_path"
fi

if run 5; then
    echo "== Stage 5: evaluation (per-subject: $exp_path/log/eval/eval.log)"
    python -m ranf.3_evaluating_neural_field "$exp_path" ${save_args[@]+"${save_args[@]}"}
    python -m ranf.summarize_evaluation_result "$exp_path"
fi

echo "[$(date)] done"
