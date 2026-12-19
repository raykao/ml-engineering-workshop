"""Smoke tests: the first tests in ml-lab. They prove CI can install the stack and run pytest."""

import sys

import numpy as np
import pandas as pd


def test_python_is_recent_enough():
    assert sys.version_info >= (3, 12)


def test_numpy_vectorized_math():
    assert np.arange(5).sum() == 10


def test_pandas_groupby():
    df = pd.DataFrame({"os": ["ubuntu", "ubuntu", "windows"], "failed": [0, 1, 1]})
    assert df.groupby("os")["failed"].mean().to_dict() == {"ubuntu": 0.5, "windows": 1.0}
