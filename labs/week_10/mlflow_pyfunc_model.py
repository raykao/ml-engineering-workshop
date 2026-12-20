"""MLflow pyfunc wrapper: raw CI-run columns in, failure probability out.

Logged with *code-based logging* (``python_model="<path to this file>"``): MLflow stores the file
rather than cloudpickling a class instance, so loading the model never unpickles code, which is the
Day 41 lesson applied to MLflow itself.
"""

from __future__ import annotations

import pandas as pd
from mlflow.models import set_model
from mlflow.pyfunc import PythonModel

from labs.week_10.service.runtime import ModelRuntime


class FailurePredictorPyfunc(PythonModel):
    def load_context(self, context) -> None:
        # ``artifacts={"bundle": <dir>}`` at log time becomes a local path at load time.
        self.runtime = ModelRuntime(context.artifacts["bundle"])
        self.runtime.warm_up()

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        records = model_input.astype(object).where(model_input.notna(), None).to_dict("records")
        probabilities = self.runtime.predict_proba(records)
        return pd.DataFrame(
            {
                "failure_probability": probabilities,
                "will_fail": probabilities >= self.runtime.threshold,
            }
        )


set_model(FailurePredictorPyfunc())
