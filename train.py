"""Train, evaluate, and export the driver drowsiness classification model."""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

CLASS_LABELS = ["Alert", "Low Vigilant", "Drowsy"]
FEATURE_NAMES = ["Frequency", "Amplitude", "Duration", "Eye_Velocity"]


def load_dataset(dataset_dir: Path):
    mean_x_path = dataset_dir / "UJI" / "Mean" / "Feature_MEAN_Blink.npy"
    mean_y_path = dataset_dir / "UJI" / "Mean" / "Label_MEAN_Blink.npy"

    if mean_x_path.exists() and mean_y_path.exists():
        X = np.load(mean_x_path).astype(np.float64)
        y_raw = np.load(mean_y_path).astype(int).ravel()
    else:
        raw_x_path = dataset_dir / "ujicoba" / "Blinks_30_All.npy"
        raw_y_path = dataset_dir / "ujicoba" / "Labels_30_All.npy"
        X = np.load(raw_x_path).mean(axis=1).astype(np.float64)
        y_raw = np.load(raw_y_path).astype(int).ravel()

    # Map original UTA-RLDD labels {0, 5, 10} -> {0, 1, 2} if needed
    unique_vals = sorted(np.unique(y_raw).tolist())
    if unique_vals == [0, 5, 10]:
        mapping = {0: 0, 5: 1, 10: 2}
        y = np.vectorize(mapping.get)(y_raw)
    else:
        y = y_raw

    return X, y


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(CLASS_LABELS)),
        yticks=np.arange(len(CLASS_LABELS)),
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#111111",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def benchmark_latency_ms(model, sample: np.ndarray, runs: int = 500) -> float:
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(sample)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / runs


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate drowsiness classifiers.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--model-out", type=Path, default=Path("model/drowsiness_model.joblib"))
    parser.add_argument("--metrics-out", type=Path, default=Path("model/metrics.json"))
    parser.add_argument("--plot-out", type=Path, default=Path("docs/confusion_matrix.png"))
    parser.add_argument(
        "--deploy-model",
        choices=["mlp", "histgb"],
        default="mlp",
        help="Model exported for real-time deployment (default: mlp for smooth generalization & <100KB size).",
    )
    args = parser.parse_args()

    X, y = load_dataset(args.dataset_dir)
    print(f"Loaded dataset: X={X.shape}, y={y.shape}, class_counts={dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "mlp": Pipeline([
            ("scaler", RobustScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=1e-3,
                    batch_size=128,
                    learning_rate_init=1e-3,
                    max_iter=300,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]),
        "svm_rbf": Pipeline([
            ("scaler", RobustScaler()),
            ("clf", SVC(C=2.0, kernel="rbf", random_state=42)),
        ]),
        "histgb": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=8,
            learning_rate=0.08,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    trained_models = {}
    sample = X_test[:1]

    for name, clf in candidates.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro"))
        cm = confusion_matrix(y_test, y_pred)
        lat_ms = benchmark_latency_ms(clf, sample, runs=200)

        results[name] = {
            "test_accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "train_seconds": round(train_sec, 2),
            "inference_ms_per_sample": round(lat_ms, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                y_test, y_pred, target_names=CLASS_LABELS, output_dict=True
            ),
        }
        trained_models[name] = clf
        print(
            f"[{name:14s}] test_acc={acc*100:6.2f}% | macro_f1={f1*100:6.2f}% "
            f"| latency={lat_ms:.3f} ms | train={train_sec:.2f}s"
        )

    # 5-fold cross-validation on chosen deployment model
    chosen_name = args.deploy_model
    chosen_model = trained_models[chosen_name]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(candidates[chosen_name], X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(
        f"\n5-Fold CV ({chosen_name}): mean={cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%"
    )

    # Save model bundle
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": chosen_name,
        "model": chosen_model,
        "feature_names": FEATURE_NAMES,
        "class_labels": CLASS_LABELS,
        "test_accuracy": results[chosen_name]["test_accuracy"],
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std_accuracy": round(float(cv_scores.std()), 4),
    }
    joblib.dump(bundle, args.model_out, compress=3)
    size_kb = os.path.getsize(args.model_out) / 1024.0
    print(f"Saved deployment model -> {args.model_out} ({size_kb:.1f} KB)")

    # Save confusion matrix plot for deployment model
    chosen_cm = np.array(results[chosen_name]["confusion_matrix"])
    plot_confusion_matrix(
        chosen_cm,
        f"Confusion Matrix - {chosen_name.upper()} (Acc: {results[chosen_name]['test_accuracy']*100:.2f}%)",
        args.plot_out,
    )
    print(f"Saved confusion matrix -> {args.plot_out}")

    # Save metrics JSON
    summary = {
        "dataset_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "feature_names": FEATURE_NAMES,
        "class_labels": CLASS_LABELS,
        "deployed_model": chosen_name,
        "deployed_model_size_kb": round(size_kb, 1),
        "deployed_cv5_accuracy_mean": round(float(cv_scores.mean()), 4),
        "deployed_cv5_accuracy_std": round(float(cv_scores.std()), 4),
        "models": results,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved metrics -> {args.metrics_out}")


if __name__ == "__main__":
    main()
