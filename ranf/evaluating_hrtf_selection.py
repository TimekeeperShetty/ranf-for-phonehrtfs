# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import sofar as sf
from omegaconf import OmegaConf
from spatialaudiometrics import lap_challenge as lap
from spatialaudiometrics import load_data as ld

from ranf.utils.config import get_direction_sets
from ranf.utils.subjects import load_extra_sofa, subject_label, subject_sofa_path
from ranf.utils.util import seed_everything


def load_hrtf(fname):
    hrtf = ld.HRTF(fname)
    return hrtf.hrir, hrtf.locs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", type=str)
    parser.add_argument("--save_results", action="store_true")
    args = parser.parse_args()

    path = Path(args.config_path)
    config = OmegaConf.load(path.joinpath("config.yaml"))

    seed_everything(config.seed)

    seen_didxs, unseen_didxs, _ = get_direction_sets(config.dataset.upsample)

    eval_path = path.joinpath("log").joinpath("eval")
    eval_path.mkdir(parents=True, exist_ok=True)
    log_name = eval_path.joinpath("eval.log")
    logging.basicConfig(filename=log_name, level=logging.INFO)

    # SOFA paths of listeners appended after SONICOM (e.g. KEMAR), see ranf/utils/subjects.py
    extra_sofa = load_extra_sofa(config.dataset.features)

    npz = np.load(config.dataset.retrieval)
    lsd_mat = npz["lsd_mat"]
    itdd_mat = npz["itdd_mat"]

    for sidx in config.dataset.test_subjects:
        if config.dataset.retrieval_priority == "itdd":
            _sidxs = np.where(itdd_mat[sidx, :] == np.min(itdd_mat[sidx, :]))[0]
            pred_sidx = _sidxs[np.argmin(lsd_mat[sidx, _sidxs])]

        elif config.dataset.retrieval_priority == "lsd":
            pred_sidx = np.argmin(lsd_mat[sidx, :])

        else:
            raise ValueError(f"Invalid retrieval option: {config.dataset.retrieval_priority}")

        prediction = subject_sofa_path(config.dataset.features, pred_sidx, extra_sofa)
        pred_hrir, _ = load_hrtf(prediction)

        label = subject_label(sidx, extra_sofa)
        fname = subject_sofa_path(config.dataset.features, sidx, extra_sofa)
        hrir, locs_deg = load_hrtf(fname)

        sofa_file = sf.read_sofa(fname)
        sofa_file.SourcePosition = locs_deg[unseen_didxs, :]
        sofa_file.MeasurementSourceAudioChannel = sofa_file.MeasurementSourceAudioChannel[unseen_didxs]

        target_path = eval_path.joinpath(f"target_{label.lower()}.sofa")
        sofa_file.Data_IR = hrir[unseen_didxs, :]
        sf.write_sofa(target_path, sofa_file)

        pred_path = eval_path.joinpath(f"pred_{label.lower()}.sofa")
        sofa_file.Data_IR = pred_hrir[unseen_didxs, :]
        sf.write_sofa(pred_path, sofa_file)

        metrics = lap.calculate_task_two_metrics(
            str(target_path),
            str(pred_path),
        )[0]

        logging.info(f"{label} evaluation")
        logging.info(f"ITD difference (µs): {metrics[0]}")
        logging.info(f"ILD difference (dB): {metrics[1]}")
        logging.info(f"LSD (dB): {metrics[2]}")

        if not args.save_results:
            os.remove(target_path)
            os.remove(pred_path)


if __name__ == "__main__":
    main()
