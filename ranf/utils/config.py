# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np

FS = 48000
FREQS = np.array(
    [
        0.0,
        187.5,
        375.0,
        562.5,
        750.0,
        937.5,
        1125.0,
        1312.5,
        1500.0,
        1687.5,
        1875.0,
        2062.5,
        2250.0,
        2437.5,
        2625.0,
        2812.5,
        3000.0,
        3187.5,
        3375.0,
        3562.5,
        3750.0,
        3937.5,
        4125.0,
        4312.5,
        4500.0,
        4687.5,
        4875.0,
        5062.5,
        5250.0,
        5437.5,
        5625.0,
        5812.5,
        6000.0,
        6187.5,
        6375.0,
        6562.5,
        6750.0,
        6937.5,
        7125.0,
        7312.5,
        7500.0,
        7687.5,
        7875.0,
        8062.5,
        8250.0,
        8437.5,
        8625.0,
        8812.5,
        9000.0,
        9187.5,
        9375.0,
        9562.5,
        9750.0,
        9937.5,
        10125.0,
        10312.5,
        10500.0,
        10687.5,
        10875.0,
        11062.5,
        11250.0,
        11437.5,
        11625.0,
        11812.5,
        12000.0,
        12187.5,
        12375.0,
        12562.5,
        12750.0,
        12937.5,
        13125.0,
        13312.5,
        13500.0,
        13687.5,
        13875.0,
        14062.5,
        14250.0,
        14437.5,
        14625.0,
        14812.5,
        15000.0,
        15187.5,
        15375.0,
        15562.5,
        15750.0,
        15937.5,
        16125.0,
        16312.5,
        16500.0,
        16687.5,
        16875.0,
        17062.5,
        17250.0,
        17437.5,
        17625.0,
        17812.5,
        18000.0,
        18187.5,
        18375.0,
        18562.5,
        18750.0,
        18937.5,
        19125.0,
        19312.5,
        19500.0,
        19687.5,
        19875.0,
        20062.5,
        20250.0,
        20437.5,
        20625.0,
        20812.5,
        21000.0,
        21187.5,
        21375.0,
        21562.5,
        21750.0,
        21937.5,
        22125.0,
        22312.5,
        22500.0,
        22687.5,
        22875.0,
        23062.5,
        23250.0,
        23437.5,
        23625.0,
        23812.5,
        24000.0,
    ]
)

LSDFREQIDX = np.array(
    [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        55,
        56,
        57,
        58,
        59,
        60,
        61,
        62,
        63,
        64,
        65,
        66,
        67,
        68,
        69,
        70,
        71,
        72,
        73,
        74,
        75,
        76,
        77,
        78,
        79,
        80,
        81,
        82,
        83,
        84,
        85,
        86,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        106,
    ]
)

TGTDIDXS003 = [4, 11, 414]

TGTDIDXS005 = [0, 4, 8, 203, 612]

TGTDIDXS019 = [
    0,
    4,
    8,
    11,
    14,
    18,
    22,
    265,
    269,
    273,
    278,
    282,
    286,
    529,
    533,
    537,
    542,
    546,
    550,
]

TGTDIDXS100 = [
    0,
    8,
    19,
    25,
    33,
    38,
    50,
    57,
    65,
    67,
    75,
    84,
    92,
    103,
    117,
    122,
    130,
    134,
    142,
    149,
    159,
    168,
    176,
    184,
    195,
    201,
    209,
    214,
    226,
    233,
    241,
    243,
    251,
    260,
    268,
    279,
    293,
    298,
    306,
    310,
    318,
    325,
    335,
    344,
    352,
    360,
    371,
    377,
    385,
    390,
    402,
    409,
    417,
    419,
    427,
    436,
    444,
    455,
    469,
    474,
    482,
    486,
    494,
    501,
    511,
    520,
    528,
    536,
    547,
    553,
    561,
    566,
    578,
    585,
    593,
    595,
    603,
    612,
    620,
    631,
    645,
    650,
    658,
    662,
    670,
    677,
    687,
    696,
    704,
    712,
    723,
    729,
    737,
    742,
    754,
    761,
    769,
    771,
    779,
    788,
]

# Phone-HRTF project: the frontal horizontal arc.
# All SONICOM directions at 0 deg elevation from azimuth -90 deg (right ear) to +90 deg (left ear)
# in 5 deg steps, ordered right -> front -> left. SONICOM stores azimuth counter-clockwise from the
# front in [0, 360), so -90 deg is stored as 270 deg (index 401) and +90 deg as 90 deg (index 414).
FRONTAL_ARC_AZIMUTHS = list(range(-90, 91, 5))
FRONTAL_ARC_DIDXS = [
    401,  # -90 (right ear)
    379,
    357,
    335,  # -75
    313,
    291,
    269,  # -60
    247,
    225,
    203,  # -45
    181,
    159,
    137,  # -30
    115,
    93,
    71,  # -15
    49,
    27,
    4,  # 0 (front)
    788,
    766,
    744,  # 15
    722,
    700,
    678,  # 30
    656,
    634,
    612,  # 45
    590,
    568,
    546,  # 60
    524,
    502,
    480,  # 75
    458,
    436,
    414,  # 90 (left ear)
]

# Sparsity level 13: the 13 measured directions on the frontal arc, every 15 deg from -90 to +90.
# The remaining 24 arc directions are predicted and scored.
TGTDIDXS013 = [401, 335, 269, 203, 137, 71, 4, 744, 678, 612, 546, 480, 414]


# 3D Audio final project: the full horizontal circle, for comparison with a VBAP interpolation on KEMAR.
# All 72 SONICOM directions at 0 deg elevation, azimuth 0 deg (front) to 355 deg in 5 deg steps,
# counter-clockwise (90 deg = left ear, 270 deg = right ear), i.e. the order SONICOM stores azimuth in.
HORIZONTAL_CIRCLE_AZIMUTHS = list(range(0, 360, 5))
HORIZONTAL_CIRCLE_DIDXS = [
    4,  # 0 (front)
    788,
    766,
    744,  # 15
    722,
    700,
    678,  # 30
    656,
    634,
    612,  # 45
    590,
    568,
    546,  # 60
    524,
    502,
    480,  # 75
    458,
    436,
    414,  # 90 (left ear)
    392,
    370,
    348,  # 105
    326,
    304,
    282,  # 120
    260,
    238,
    216,  # 135
    194,
    172,
    150,  # 150
    128,
    106,
    84,  # 165
    62,
    40,
    18,  # 180 (back)
    775,
    753,
    731,  # 195
    709,
    687,
    665,  # 210
    643,
    621,
    599,  # 225
    577,
    555,
    533,  # 240
    511,
    489,
    467,  # 255
    445,
    423,
    401,  # 270 (right ear)
    379,
    357,
    335,  # 285
    313,
    291,
    269,  # 300
    247,
    225,
    203,  # 315
    181,
    159,
    137,  # 330
    115,
    93,
    71,  # 345
    49,
    27,
]

# Sparsity level 24: the 24 measured directions on the horizontal circle, every 15 deg from 0 to 345 deg.
# The remaining 48 circle directions are predicted and scored.
TGTDIDXS024 = HORIZONTAL_CIRCLE_DIDXS[::3]


def get_direction_sets(upsample):
    """Directions used for a sparsity level.

    Args:
        upsample (int): Sparsity level, i.e. the number of measured directions (3, 5, 13, 19, 24 or 100)

    Returns:
        seen_didxs (list): Measured directions of a target subject (used for retrieval and adaptation)
        unseen_didxs (list): Directions to predict and score (domain minus seen, in domain order)
        domain_didxs (list): All directions the model is trained and evaluated on.
            The full SONICOM sphere (793 directions) for 3, 5, 19 and 100; the frontal arc for 13;
            the full horizontal circle for 24.
    """
    full_sphere = {3: TGTDIDXS003, 5: TGTDIDXS005, 19: TGTDIDXS019, 100: TGTDIDXS100}

    if upsample == 13:
        seen_didxs, domain_didxs = TGTDIDXS013, FRONTAL_ARC_DIDXS
    elif upsample == 24:
        seen_didxs, domain_didxs = TGTDIDXS024, HORIZONTAL_CIRCLE_DIDXS
    elif upsample in full_sphere:
        seen_didxs, domain_didxs = full_sphere[upsample], list(range(793))
    else:
        raise ValueError(f"upsample should be in (3, 5, 13, 19, 24, 100) but is {upsample}.")

    seen_set = set(seen_didxs)
    unseen_didxs = [didx for didx in domain_didxs if didx not in seen_set]
    return list(seen_didxs), unseen_didxs, list(domain_didxs)


def _check_horizontal_directions(locs_deg, didxs, azimuths, name):
    """Check that `didxs` point at 0 deg elevation and the given azimuths for every subject.

    Args:
        locs_deg (np.array): Source positions (azimuth, elevation, distance) in degrees, [nsubjects, 793, 3]
        didxs (list): Direction indices to check
        azimuths (list): Expected azimuths in degrees, in the same order as `didxs`
        name (str): Name of the direction set, for the error message
    """
    locs = locs_deg[:, didxs, :]
    # Compare azimuths on the circle so that e.g. -90 and 270 count as the same direction
    azimuth_error = (locs[..., 0] - np.array(azimuths)[None, :] + 180.0) % 360.0 - 180.0
    assert np.allclose(locs[..., 1], 0.0, atol=0.5), f"{name} directions should be at 0 deg elevation"
    assert np.allclose(azimuth_error, 0.0, atol=0.5), f"{name} directions do not match the SONICOM grid"


def check_frontal_arc(locs_deg):
    """Check that FRONTAL_ARC_DIDXS points at the expected directions for every subject.

    Args:
        locs_deg (np.array): Source positions (azimuth, elevation, distance) in degrees, [nsubjects, 793, 3]
    """
    _check_horizontal_directions(locs_deg, FRONTAL_ARC_DIDXS, FRONTAL_ARC_AZIMUTHS, "Frontal-arc")


def check_horizontal_circle(locs_deg):
    """Check that HORIZONTAL_CIRCLE_DIDXS points at the expected directions for every subject.

    Args:
        locs_deg (np.array): Source positions (azimuth, elevation, distance) in degrees, [nsubjects, 793, 3]
    """
    _check_horizontal_directions(locs_deg, HORIZONTAL_CIRCLE_DIDXS, HORIZONTAL_CIRCLE_AZIMUTHS, "Horizontal-circle")


def check_domain(locs_deg, upsample):
    """Run the grid check that belongs to a sparsity level (only the horizontal levels need one).

    Args:
        locs_deg (np.array): Source positions (azimuth, elevation, distance) in degrees, [nsubjects, 793, 3]
        upsample (int): Sparsity level
    """
    if upsample == 13:
        check_frontal_arc(locs_deg)
    elif upsample == 24:
        check_horizontal_circle(locs_deg)
