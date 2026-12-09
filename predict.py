import json
from pathlib import Path

import joblib
import numpy as np


def read_pixels(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 8 or any(
        not isinstance(row, list) or len(row) != 8 for row in data
    ):
        raise ValueError("Expected an 8 x 8 JSON matrix.")
    if any(type(value) not in (int, float) or not 0 <= value <= 16
           for row in data for value in row):
        raise ValueError("Pixel values must be numbers between 0 and 16.")
    return np.asarray(data, dtype=float).reshape(1, 64)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Classify an 8 x 8 digit matrix.")
    parser.add_argument("input", help="Path to an 8 x 8 JSON matrix")
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).with_name("artifacts") / "model.joblib")
    args = parser.parse_args()
    try:
        pixels = read_pixels(args.input)
        model = joblib.load(args.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    probabilities = model.predict_proba(pixels)[0]
    print(json.dumps({
        "digit": int(model.predict(pixels)[0]),
        "probabilities": dict(zip(map(str, model.classes_), probabilities.tolist())),
    }, indent=2))
