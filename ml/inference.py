"""Code that SageMaker runs inside the endpoint."""
import json
import os

import joblib
import pandas as pd

FEATURES = ["motor_temp_c", "vibration_mm_s", "motor_current_a",
            "thread_breaks_per_hour", "hours_since_service"]


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type):
    if content_type != "application/json":
        raise ValueError("Send application/json")
    reading = json.loads(body)
    return pd.DataFrame([{name: float(reading[name]) for name in FEATURES}])


def predict_fn(data, model):
    return float(model.predict_proba(data)[0, 1])


def output_fn(probability, accept):
    result = {"risk_probability": round(probability, 4),
              "risk_level": "HIGH" if probability >= 0.5 else "LOW"}
    return json.dumps(result), "application/json"
