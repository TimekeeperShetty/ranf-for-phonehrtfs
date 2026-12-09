# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Where each subject index comes from.

Subject indices 0-199 are SONICOM P0001-P0200. Listeners added with
`compute_spec_ild_itd_for_sonicom_datasets.py --extra_sofa` (e.g. KEMAR) follow as 200, 201, ...
and their SOFA paths are stored in the features npz under `extra_sofa`.
Without extra listeners, indices >= 200 keep MERL's meaning (LAP challenge task-2 files).
"""

from pathlib import Path

import numpy as np

N_SONICOM = 200
SONICOM_HRTF_TYPE = "FreeFieldCompMinPhase_48kHz"


def load_extra_sofa(features_path):
    """SOFA paths of the extra listeners stored in the features npz ([] if there are none)."""
    npz = np.load(features_path)
    if "extra_sofa" not in npz.files:
        return []
    return [str(x) for x in npz["extra_sofa"]]


def subject_sofa_path(features_path, sidx, extra_sofa, upsample=None):
    """SOFA file of subject `sidx`.

    Args:
        features_path (str): Path to the features npz (`<sonicom_path>/<npz dir>/features_*.npz`)
        sidx (int): Subject index
        extra_sofa (list): Output of `load_extra_sofa`
        upsample (int, optional): Sparsity level, only needed for MERL's LAP challenge files
    """
    sonicom_path = Path(features_path).parent.parent
    if sidx < N_SONICOM:
        return sonicom_path.joinpath("subjects").joinpath(f"P{sidx+1:04}_{SONICOM_HRTF_TYPE}.sofa")

    if sidx - N_SONICOM < len(extra_sofa):
        return Path(extra_sofa[sidx - N_SONICOM])

    if upsample is None:
        raise ValueError(f"Subject {sidx} is neither a SONICOM subject nor an extra listener")
    lap_path = sonicom_path.joinpath("lap-task2-upsampled").joinpath(f"{upsample:003}")
    return lap_path.joinpath(f"LAPtask2_{upsample}_{sidx+1-N_SONICOM}.sofa")


def subject_label(sidx, extra_sofa):
    """Name used in logs and output files: P0001-P0200 for SONICOM, the file prefix (e.g. KEMAR) for extras."""
    if sidx < N_SONICOM or sidx - N_SONICOM >= len(extra_sofa):
        return f"P{sidx+1:04}"
    return Path(extra_sofa[sidx - N_SONICOM]).stem.split("_")[0]
