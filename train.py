import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).with_name("artifacts")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def gallery(images, titles, name):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, title in zip(axes.flat, images, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=16)
        ax.set_title(title)
    save(fig, name)


def plot_neighbor_cases(model, digits, train, test, predicted, pair):
    _, actual, mistaken_for = pair
    rows = np.flatnonzero((digits.target[test] == actual) & (predicted == mistaken_for))[:2]
    queries = test[rows]
    estimator = model.named_steps["kneighborsclassifier"]
    distances, indices = estimator.kneighbors(digits.data[queries])
    neighbors = train[indices]

    fig, axes = plt.subplots(len(queries), indices.shape[1] + 1,
                             squeeze=False, figsize=(11, len(queries) * 2.8 + 0.7))
    fig.suptitle("How the training neighbors voted", fontweight="bold")
    for row_axes, query, near, distance in zip(axes, queries, neighbors, distances):
        votes = digits.target[near]
        votes_for_prediction = np.count_nonzero(votes == mistaken_for)
        row_axes[0].set_title(
            f"Held out: {actual} as {mistaken_for}\n"
            f"{votes_for_prediction}/{len(votes)} votes for {mistaken_for}",
            color="#9a3412", fontsize=10,
        )
        for ax, label, dist in zip(row_axes[1:], votes, distance):
            ax.set_title(f"Training digit {label}\nDistance {dist:.1f}", fontsize=10)
        for ax, index in zip(row_axes, [query, *near]):
            ax.imshow(digits.images[index], cmap="gray", vmin=0, vmax=16)
            ax.axis("off")
    save(fig, "neighbor_cases.png")


def main():
    OUT.mkdir(exist_ok=True)
    digits = load_digits()
    train, test = train_test_split(
        np.arange(len(digits.target)), test_size=0.2,
        random_state=42, stratify=digits.target,
    )
    X, y = digits.data, digits.target
    labels = np.arange(10)
    examples = [train[np.flatnonzero(y[train] == label)[0]] for label in labels]
    gallery(digits.images[examples], labels, "examples.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, np.bincount(y[train]))
    axes[0].set(xlabel="Digit", ylabel="Training images", xticks=labels)
    axes[1].hist(X[train].ravel(), bins=np.arange(18) - 0.5, rwidth=0.9)
    axes[1].set(xlabel="Pixel intensity (0 to 16)", ylabel="Training pixels")
    save(fig, "distributions.png")

    models = {
        "Dummy": make_pipeline(DummyClassifier(strategy="most_frequent")),
        "KNN": make_pipeline(KNeighborsClassifier(n_neighbors=5)),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name, pipeline in models.items():
        summary = cross_validate(pipeline, X[train], y[train], cv=cv,
                                 scoring=["accuracy", "f1_macro"], error_score="raise")
        scores[name] = {
            "macro_f1_mean": float(summary["test_f1_macro"].mean()),
            "macro_f1_std": float(summary["test_f1_macro"].std()),
            "accuracy_mean": float(summary["test_accuracy"].mean()),
            "fit_seconds_mean": float(summary["fit_time"].mean()),
            "score_seconds_mean": float(summary["score_time"].mean()),
        }
    winner = max(scores, key=lambda name: scores[name]["macro_f1_mean"])
    model = models[winner].fit(X[train], y[train])
    predicted = model.predict(X[test])
    matrix = confusion_matrix(y[test], predicted, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, colorbar=False, cmap="Blues")
    save(fig, "confusion_matrix.png")
    mistakes = np.flatnonzero(y[test] != predicted)
    if mistakes.size:
        shown = mistakes[:10]
        gallery(digits.images[test[shown]],
                [f"True {y[test[i]]} / Pred {predicted[i]}" for i in shown],
                "misclassifications.png")
    pairs = sorted(
        ((int(matrix[a, b]), int(a), int(b)) for a in labels for b in labels
         if a != b and matrix[a, b]),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    if winner == "KNN" and pairs:
        plot_neighbor_cases(model, digits, train, test, predicted, pairs[0])
    report = {
        "dataset_shape": list(X.shape),
        "train_size": len(train),
        "test_size": len(test),
        "selected_model": winner,
        "cross_validation": scores,
        "holdout": classification_report(y[test], predicted, labels=labels,
                                         output_dict=True, zero_division=0),
        "confusion_pairs": [{"actual": a, "predicted": b, "count": count} for count, a, b in pairs],
        "held_out_errors": int(mistakes.size),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUT / "example.json").write_text(
        json.dumps(digits.images[examples[3]].astype(int).tolist(), indent=2) + "\n",
        encoding="utf-8",
    )
    joblib.dump(model, OUT / "model.joblib", compress=3)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
