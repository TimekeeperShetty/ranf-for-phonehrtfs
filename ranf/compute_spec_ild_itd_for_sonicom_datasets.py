# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ranf.utils.util import extract_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str)
    parser.add_argument("output_path", type=str)
    parser.add_argument("--calibrate_itdoffset", action="store_true")
    parser.add_argument(
        "--extra_sofa",
        type=str,
        nargs="+",
        default=[],
        help="Extra listeners (e.g. KEMAR) appended after the SONICOM subjects, as subject indices 200, 201, ...",
    )
    args = parser.parse_args()

    sofa_paths = sorted(Path(args.input_path).glob("*.sofa"))
    extra_paths = [Path(x).resolve() for x in args.extra_sofa]
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    specs, ilds, itds, locs = [], [], [], []
    for idx, path in enumerate(tqdm(sofa_paths + extra_paths)):
        spec, ild, itd, loc = extract_features(path)

        if idx < len(sofa_paths):
            assert int(path.stem.split("_")[0][1:]) - 1 == idx, (idx, path)
        assert len(itd) == 793, f"HRTF should follow the SONICOM spatial grid: {path}"

        if args.calibrate_itdoffset:
            # 4 and 414 correspond to the front and left, respectively.
            alpha = (itd[414] - itd[4]) / (loc[414, 0] - loc[4, 0])
            beta = itd[4] / alpha
            loc[:, 0] = (loc[:, 0] + beta + 360) % 360

        specs.append(spec.astype(np.float32))
        ilds.append(ild.astype(np.float32))
        itds.append(np.array(itd))
        locs.append(loc.astype(np.float32))

    if args.calibrate_itdoffset:
        output_path = output_path.joinpath("features_and_locs_with_azimuth_calibration.npz")
    else:
        output_path = output_path.joinpath("features_and_locs_wo_azimuth_calibration.npz")

    np.savez(
        output_path,
        specs=np.array(specs),
        ilds=np.array(ilds),
        itds=np.array(itds),
        locs=np.array(locs),
        # Paths of the listeners appended after the SONICOM subjects (empty for plain SONICOM)
        extra_sofa=np.array([str(x) for x in extra_paths], dtype=str),
    )


if __name__ == "__main__":
    main()
