"""A self-contained MLflow model for the CI-failure network (Day 38).

The artifact takes the *raw* CI-run columns (the same ones a platform would have at queue time) and
returns a failure probability. Inside it are the fitted scikit-learn preprocessor, the PyTorch weights
and the network shape. Nothing about training (data, optimizer, seeds) is needed to serve it.

Why a custom ``pyfunc`` instead of ``mlflow.pytorch.log_model``: the network alone would expect
pre-processed float arrays, and the preprocessing would live in a separate script that someone has to
keep in sync. Packaging both together removes that whole class of training/serving skew.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch

from labs.common.make_ci_dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES

INPUT_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


class CIFailureNet(mlflow.pyfunc.PythonModel):
    """Raw CI-run DataFrame in, probability of failure out (a DataFrame with one column)."""

    def load_context(self, context) -> None:
        from labs.week_05.train import (
            MLP,  # imported here so the staged ``code_paths`` are already on sys.path
        )

        config = json.loads(Path(context.artifacts["config"]).read_text())
        self.preprocessor = joblib.load(context.artifacts["preprocessor"])
        self.net = MLP(config["n_in"], hidden=tuple(config["hidden"]), dropout=config["dropout"])
        self.net.load_state_dict(torch.load(context.artifacts["weights"], map_location="cpu", weights_only=True))
        self.net.eval()

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        x = self.preprocessor.transform(model_input)
        x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy(x))).numpy()
        return pd.DataFrame({"failure_probability": p.astype(np.float64)})
