import json
import pandas as pd
import xgboost as xgb

# Load model configuration
with open("feature_config.json", "r") as f:
    config = json.load(f)

FEATURES = config["features"]
THRESHOLD = config["threshold"]

# Load trained XGBoost model
model = xgb.XGBClassifier()
model.load_model("predictx_xgboost.json")


def predict_machine_failure(sensor_data):
    """Predict machine failure from eight sensor features."""

    input_df = pd.DataFrame([sensor_data], columns=FEATURES)

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= THRESHOLD)

    return {
        "prediction": prediction,
        "result": "Machine Failure" if prediction else "No Failure",
        "failure_probability": round(probability, 4),
        "threshold": THRESHOLD
    }


if __name__ == "__main__":
    sample = {
        "air_temperature": 300.0,
        "process_temperature": 310.0,
        "rotational_speed": 1500,
        "torque": 40.0,
        "tool_wear": 100,
        "type_h": 0,
        "type_l": 1,
        "type_m": 0
    }

    print(predict_machine_failure(sample))
