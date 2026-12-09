# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from ranf.utils.config import (
    FRONTAL_ARC_DIDXS,
    HORIZONTAL_CIRCLE_AZIMUTHS,
    HORIZONTAL_CIRCLE_DIDXS,
    check_domain,
    get_direction_sets,
)


@pytest.mark.parametrize(
    "upsample, n_seen, n_domain",
    [(3, 3, 793), (5, 5, 793), (13, 13, 37), (19, 19, 793), (24, 24, 72), (100, 100, 793)],
)
def test_direction_sets(upsample, n_seen, n_domain):
    seen, unseen, domain = get_direction_sets(upsample)
    assert len(seen) == n_seen
    assert len(domain) == n_domain
    assert len(set(domain)) == n_domain
    assert set(seen) <= set(domain)
    assert set(seen).isdisjoint(unseen)
    assert sorted(seen + unseen) == sorted(domain)


def test_horizontal_circle_layout():
    seen, unseen, domain = get_direction_sets(24)
    assert len(unseen) == 48
    # Measured every 15 deg starting at the front, as in the VBAP comparison
    assert [HORIZONTAL_CIRCLE_AZIMUTHS[domain.index(d)] for d in seen] == list(range(0, 360, 15))
    # The frontal arc is part of the circle
    assert set(FRONTAL_ARC_DIDXS) <= set(HORIZONTAL_CIRCLE_DIDXS)


def _sonicom_like_grid():
    """Source positions with the horizontal-plane indices at their expected azimuths, other entries off-plane."""
    locs = np.zeros((1, 793, 3))
    locs[..., 1] = 45.0
    locs[..., 2] = 1.5
    locs[0, HORIZONTAL_CIRCLE_DIDXS, 0] = HORIZONTAL_CIRCLE_AZIMUTHS
    locs[0, HORIZONTAL_CIRCLE_DIDXS, 1] = 0.0
    return locs


@pytest.mark.parametrize("upsample", [13, 24])
def test_check_domain(upsample):
    locs = _sonicom_like_grid()
    check_domain(locs, upsample)

    broken = locs.copy()
    broken[0, HORIZONTAL_CIRCLE_DIDXS[0], 0] = 10.0
    with pytest.raises(AssertionError):
        check_domain(broken, upsample)
