# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ranf.utils.config import LSDFREQIDX, check_domain, get_direction_sets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str)
    parser.add_argument("ouput_path", type=str)
    parser.add_argument("upsample", type=int)
    parser.add_argument("test_size", type=int)
    parser.add_argument("--skip_78", action="store_true")
    parser.add_argument("--calibrate_itdoffset", action="store_true")
    args = parser.parse_args()

    Path(args.ouput_path).mkdir(parents=True, exist_ok=True)

    seen_didxs, _, _ = get_direction_sets(args.upsample)

    # Load specs and ITDs
    if args.calibrate_itdoffset:
        npz_path = Path(args.input_path).joinpath("features_and_locs_with_azimuth_calibration.npz")
    else:
        npz_path = Path(args.input_path).joinpath("features_and_locs_wo_azimuth_calibration.npz")

    npz = np.load(npz_path)
    if not args.calibrate_itdoffset:
        check_domain(npz["locs"], args.upsample)

    specs = npz["specs"][:, seen_didxs, :, :]
    itds = npz["itds"][:, seen_didxs]
    nsubjects = itds.shape[0]
    # Extra listeners (e.g. KEMAR) are appended after SONICOM and are always test subjects
    n_extra = len(npz["extra_sofa"]) if "extra_sofa" in npz.files else 0
    nsubjects_train_valid = nsubjects - n_extra - args.test_size
    assert (
        nsubjects_train_valid > 79
    ), "The number of training subjects is assumed to be large enough to exclude the 78th subject"

    # Compute the distance matrices
    specs = 20 * np.log10(specs[..., LSDFREQIDX] + 1e-15)
    lsd_mat = np.inf * np.ones((nsubjects, nsubjects), dtype=np.float32)
    itdd_mat = np.inf * np.ones((nsubjects, nsubjects), dtype=np.float32)

    for n in tqdm(range(nsubjects_train_valid)):
        if args.skip_78 and n == 78:
            continue

        for m in range(n + 1, nsubjects):
            if args.skip_78 and m == 78:
                continue

            mse = np.mean(np.square(specs[n, ...] - specs[m, ...]), -1)
            lsd = np.mean(np.sqrt(mse))
            lsd_mat[n, m] = lsd
            lsd_mat[m, n] = lsd

            itdd = np.mean(np.abs(itds[n, :] - itds[m, :]))
            itdd_mat[n, m] = itdd
            itdd_mat[m, n] = itdd

    lsd_mat[:, nsubjects_train_valid:] = np.inf
    itdd_mat[:, nsubjects_train_valid:] = np.inf

    np.savez(
        Path(args.ouput_path).joinpath("lsd_itdd_mats.npz"),
        lsd_mat=lsd_mat,
        itdd_mat=itdd_mat,
    )


if __name__ == "__main__":
    main()
