"""The pre-registered sigma selection rule (calibrate.py) on synthetic data."""
import numpy as np
import pandas as pd

from calibrate import choose, next_extra_sigma, rule_stats

BASE = {"arc_easy": 0.45, "piqa": 0.65, "sciq": 0.74}


def _df(drops):  # drops: {sigma: (arc, piqa, sciq) median drop in points}; 20 seeds, symmetric around median
    rows = []
    for s, d in drops.items():
        for t, dd in zip(BASE, d):
            for k in range(20):
                rows.append(dict(sigma=s, task=t, acc=BASE[t] + (dd + (k - 9.5) * 0.5) / 100))
    return pd.DataFrame(rows)


def test_choose_closest_to_minus3():
    st = rule_stats(_df({1e-4: (0, 0, 0), 2e-4: (-1, -2, -2), 4e-4: (-3, -3, -4), 8e-4: (-6, -7, -9)}), BASE)
    assert st.eligible.tolist() == [False, True, True, False]
    assert choose(st) == 4e-4                     # avg -3.33 is closer to -3 than -1.67


def test_chance_floor_blocks():
    # avg -5 but sciq median at 74-48=26% < 28.06% floor
    st = rule_stats(_df({1e-3: (2, 2, -48 + 29)}), BASE)
    assert np.isclose(st.avg_med[0], (2 + 2 - 19) / 3)
    st = rule_stats(_df({1e-3: (10, 10, -48)}), BASE)
    assert not st.no_task_at_chance[0] and not st.eligible[0]


def test_fallbacks():
    st = rule_stats(_df({1e-4: (0, 0, 0), 2e-4: (-0.5, 0, -0.5)}), BASE)
    assert choose(st) is None and np.isclose(next_extra_sigma(st), 4e-4)      # extend upward x2
    st = rule_stats(_df({1e-4: (0, 0, 0), 4e-4: (-8, -8, -8)}), BASE)
    assert np.isclose(next_extra_sigma(st), 2e-4)                             # geometric mean
    st = rule_stats(_df({3e-3: (0, 0, 0)}), BASE)
    assert next_extra_sigma(st) is None                                       # 6e-3 > cap 0.005
