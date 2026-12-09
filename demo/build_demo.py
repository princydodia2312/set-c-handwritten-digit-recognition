"""Export the fitted KNN training rows and ten held-out examples to a static demo."""
import argparse
import base64
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def build(model_path, destination):
    data = load_digits()
    train, test = train_test_split(
        np.arange(len(data.target)), test_size=0.2, stratify=data.target, random_state=42
    )
    model = joblib.load(model_path)
    knn = model.named_steps["kneighborsclassifier"]
    np.testing.assert_array_equal(knn._fit_X, data.data[train])
    np.testing.assert_array_equal(knn.classes_[knn._y], data.target[train])
    assert knn.n_neighbors == 5 and knn.weights == "uniform" and knn.effective_metric_ == "euclidean"
    labels = data.target[train]
    examples = []
    for digit in range(10):
        candidates = test[data.target[test] == digit]
        # Show the recurring 8-to-1 error discussed in the submission.
        for i in candidates:
            pixels = data.data[[i]]
            predicted = int(model.predict(pixels)[0])
            distances, nearest = knn.kneighbors(pixels, n_neighbors=6)
            if len(set(distances[0])) < 6 or (digit == 8 and predicted != 1):
                continue
            examples.append({"id": int(i), "label": digit, "pixels": pixels[0].astype(int).tolist()})
            break
        else:
            raise ValueError(f"No suitable held-out example for digit {digit}")
    matrix = np.column_stack((labels, data.data[train])).astype(np.uint8)
    payload = {"rows": base64.b64encode(matrix.tobytes()).decode(), "samples": examples}
    template = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace("__MODEL_DATA__", json.dumps(payload)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts/model.joblib")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("index.html"))
    args = parser.parse_args()
    build(args.model, args.output)
