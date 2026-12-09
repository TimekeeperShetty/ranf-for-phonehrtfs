# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
import logging
import os
import pathlib

import numpy as np
import sofar as sf
import torch
from omegaconf import OmegaConf
from spatialaudiometrics import lap_challenge as lap

from ranf.utils import neural_field_icassp as neural_field
from ranf.utils.config import get_direction_sets
from ranf.utils.reconstruction import hrtf2hrir_minph
from ranf.utils.sonicom_dataset_retrieval import SONICOMMultiInference
from ranf.utils.subjects import subject_label
from ranf.utils.util import db2linear, linear2db, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", type=str)
    parser.add_argument(
        "--save_results",
        action="store_true",
        help="Save the predictions (prediction.npz) and keep the target/pred SOFA files of the unseen directions",
    )
    args = parser.parse_args()

    path = pathlib.Path(args.config_path)
    config = OmegaConf.load(path.joinpath("config.yaml"))
    seed_everything(config.seed)

    # Only the directions in the domain are predicted (all 793 for the full-sphere sparsity levels)
    _, unseen_didxs, domain_didxs = get_direction_sets(config.dataset.upsample)
    unseen_in_domain = [domain_didxs.index(didx) for didx in unseen_didxs]

    log = path.joinpath("log")
    log.mkdir(parents=True, exist_ok=True)
    log.joinpath("eval").mkdir(parents=True, exist_ok=True)
    log_name = log.joinpath("eval").joinpath("eval.log")
    logging.basicConfig(filename=log_name, level=logging.INFO)

    eval_dataset = SONICOMMultiInference(config.dataset)

    model = getattr(neural_field, config.model.name)(**config.model.config)
    model = model.to(config.device)
    model.load_state_dict(torch.load(path.joinpath("adaptation.ckpt"), map_location=config.device))

    logging.info("Start evaluation...")
    model.eval()
    pred_dbs, pred_itds, pred_hrirs, labels = [], [], [], []
    for data in eval_dataset:
        sidx = int(data[-2][0])
        label = subject_label(sidx, eval_dataset.extra_sofa)
        sofa_file, hrir = data[:2]
        tgt_loc, ret_specs, ret_itds, _, tgt_sidx, ret_sidxs = (
            torch.tensor(x[domain_didxs]).to(config.device) for x in data[2:]
        )
        ret_specs_db = linear2db(ret_specs)
        pred_db, pred_itd = model(ret_specs_db, ret_itds, tgt_loc, tgt_sidx, ret_sidxs)

        pred_db = pred_db.detach().to("cpu").numpy()
        pred = db2linear(pred_db)
        pred_itd = pred_itd.detach().to("cpu").numpy()
        pred_hrir = hrtf2hrir_minph(pred, itd=pred_itd, nfft=hrir.shape[-1])

        target_path = log.joinpath("eval").joinpath(f"target_{label.lower()}.sofa")
        pred_path = log.joinpath("eval").joinpath(f"pred_{label.lower()}.sofa")

        sofa_file.Data_IR = sofa_file.Data_IR[unseen_didxs, :, :]
        sofa_file.SourcePosition = sofa_file.SourcePosition[unseen_didxs, :]
        sofa_file.MeasurementSourceAudioChannel = sofa_file.MeasurementSourceAudioChannel[unseen_didxs]
        sf.write_sofa(target_path, sofa_file)

        sofa_file.Data_IR = pred_hrir.astype(np.float64)[unseen_in_domain, :]
        sf.write_sofa(pred_path, sofa_file)

        metrics = lap.calculate_task_two_metrics(str(target_path), str(pred_path))[0]

        logging.info(f"{label} evaluation")
        logging.info(f"ITD difference (µs): {metrics[0]}")
        logging.info(f"ILD difference (dB): {metrics[1]}")
        logging.info(f"LSD (dB): {metrics[2]}")

        if not args.save_results:
            os.remove(target_path)
            os.remove(pred_path)

        pred_dbs.append(pred_db)
        pred_itds.append(pred_itd)
        pred_hrirs.append(pred_hrir.astype(np.float32))
        labels.append(label)

    if args.save_results:
        np.savez(
            log.joinpath("eval").joinpath("prediction.npz"),
            pred_dbs=np.array(pred_dbs),
            pred_itds=np.array(pred_itds),
            # Reconstructed (minimum-phase + ITD) HRIRs at every domain direction, [nsubjects, ndomain, 2, ntaps]
            pred_hrirs=np.array(pred_hrirs),
            domain_didxs=np.array(domain_didxs),
            unseen_didxs=np.array(unseen_didxs),
            subjects=np.array(labels, dtype=str),
        )


if __name__ == "__main__":
    main()
