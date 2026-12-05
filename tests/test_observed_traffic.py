from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.observed_traffic import ObservedTrafficWindows, purged_splits


def test_lazy_windows_keep_time_order_and_hide_missing_targets():
    values = np.ones((200, 2, 2), dtype=np.float32)
    values[:, :, 0] = np.arange(200)[:, None]+1
    values[12, 1, 0] = 0.
    values[0, 1, 0] = np.nan
    d = ObservedTrafficWindows(values, [0], mean=10, std=2)
    sample = d[0]
    assert sample["X"].shape == (2, 12, 3)
    np.testing.assert_array_equal(sample["X"][0, :, 0], (np.arange(12)+1-10)/2)
    assert sample["X"][1, 0, 0] == 0
    assert sample["X"][1, 0, 2] == 0
    assert not sample["Y_valid"][1, 0]
    assert np.isnan(sample["Y"][1, 0])
    assert sample["Y"][0, 0] == 13


def test_split_footprints_do_not_share_any_snapshot():
    splits = purged_splits(1000, 12, 12)
    for a, b in (("train", "validation"), ("validation", "test")):
        assert max(splits[a])+23 < min(splits[b])
    with pytest.raises(ValueError): purged_splits(12, 12, 12)


def test_lazy_sample_cannot_access_future_beyond_its_target():
    values = np.ones((100, 2, 2))
    d = ObservedTrafficWindows(values, [0], mean=1, std=1)
    first = d[0]
    values[24:, :, 0] = 10000
    second = d[0]
    np.testing.assert_array_equal(first["X"], second["X"])
    np.testing.assert_array_equal(first["Y"], second["Y"])
