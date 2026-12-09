# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
import re
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", type=str)
    args = parser.parse_args()

    eval_path = Path(args.config_path).joinpath("log").joinpath("eval")
    with open(eval_path.joinpath("eval.log")) as f:
        lines = f.readlines()

    results = {"ITD": [[], []], "ILD": [[], []], "LSD": [[], []]}
    threhold = {"ITD": 62.5, "ILD": 4.4, "LSD": 7.4}
    # Extra listeners (e.g. KEMAR) are reported on their own, not averaged with the SONICOM subjects
    extra = {}

    label = None
    for line in lines:
        tmp = line.split(":")[2].split()[0]
        if line.rstrip().endswith(" evaluation"):
            label = tmp

        for key in results.keys():
            if key in line:
                x = float(line.rstrip().split(":")[-1])
                if not re.match(r"^P\d{4}$", label):
                    extra.setdefault(label, {})[key] = x
                    continue
                results[key][0].append(x)
                if x > threhold[key]:
                    results[key][1].append(int(label[1:]))

    for key in results.keys():
        if not results[key][0]:
            continue
        print(key)
        print(f"Mean: {np.mean(results[key][0])}")
        print(f"Max:  {np.max(results[key][0])}")
        print(f"Subjects over threshold: {results[key][1]}")

    for label, metrics in extra.items():
        print(label)
        for key, x in metrics.items():
            print(f"{key}: {x}")


if __name__ == "__main__":
    main()
