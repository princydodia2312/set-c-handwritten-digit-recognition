import json
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).with_name("artifacts") / "model.joblib"


def validate_pixels(data):
    if not isinstance(data, list) or len(data) != 8 or any(
        not isinstance(row, list) or len(row) != 8 for row in data
    ):
        raise ValueError("Expected an 8 x 8 JSON matrix.")
    if any(type(value) not in (int, float) or not 0 <= value <= 16
           for row in data for value in row):
        raise ValueError("Pixel values must be numbers between 0 and 16.")
    return np.asarray(data, dtype=float).reshape(1, 64)


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def classify(model, pixels):
    probabilities = model.predict_proba(pixels)[0]
    return {
        "digit": int(model.classes_[probabilities.argmax()]),
        "probabilities": dict(zip(map(str, model.classes_), probabilities.tolist())),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Classify an 8 x 8 digit matrix.")
    parser.add_argument("input", help="Path to an 8 x 8 JSON matrix")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    try:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        pixels = validate_pixels(data)
        model = load_model(args.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(classify(model, pixels), indent=2))


if __name__ == "__main__":
    main()
