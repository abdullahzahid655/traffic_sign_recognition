# ============================================================
# utils/evaluator.py — Model Evaluation & Metrics
# ============================================================

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, top_k_accuracy_score)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

def _class_label(i: int) -> str:
    """Return class name string, falling back gracefully for unknown IDs."""
    if i < len(config.CLASS_NAMES):
        return f"[{i}] {config.CLASS_NAMES[i][:20]}"
    return f"[{i}] Class {i}"

from utils.visualizer import (plot_confusion_matrix, plot_full_confusion_matrix,
                               plot_misclassified, plot_model_comparison)


def evaluate_model(model, X_test: np.ndarray, y_test_cat: np.ndarray,
                   y_test: np.ndarray, model_name: str = "Model",
                   verbose: bool = True) -> dict:
    """
    Full evaluation pipeline for a trained Keras model.

    Parameters
    ----------
    model       : trained keras.Model
    X_test      : test images (N, H, W, C), float [0, 1]
    y_test_cat  : one-hot encoded test labels (N, C)
    y_test      : integer class labels (N,)
    model_name  : display name for plots
    verbose     : print metrics

    Returns
    -------
    dict with accuracy, top-5 accuracy, predictions, confusion matrix, report
    """
    # ── Predictions ─────────────────────────────────────────
    y_prob = model.predict(X_test, batch_size=64, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    # ── Metrics ─────────────────────────────────────────────
    test_loss, test_acc = model.evaluate(X_test, y_test_cat,
                                          batch_size=64, verbose=0)
    top5_acc = top_k_accuracy_score(y_test, y_prob, k=5, labels=list(range(y_prob.shape[1])))

    # Use the union of all labels present in y_true and y_pred
    all_cls    = sorted(set(y_test.tolist()) | set(y_pred.tolist()))
    tgt_names  = [_class_label(i) for i in all_cls]

    report = classification_report(
        y_test, y_pred,
        labels=all_cls,
        target_names=tgt_names,
        output_dict=True,
        zero_division=0
    )

    if verbose:
        print(f"\n{'═'*55}")
        print(f"  Evaluation Results — {model_name}")
        print(f"{'═'*55}")
        print(f"  Test Loss      : {test_loss:.4f}")
        print(f"  Test Accuracy  : {test_acc*100:.2f}%")
        print(f"  Top-5 Accuracy : {top5_acc*100:.2f}%")
        print(f"  Macro F1-Score : {report['macro avg']['f1-score']*100:.2f}%")
        print(f"{'═'*55}\n")
        print(classification_report(
            y_test, y_pred,
            labels=all_cls,
            target_names=tgt_names,
            zero_division=0
        ))

    return {
        "model_name":    model_name,
        "test_loss":     test_loss,
        "test_accuracy": test_acc,
        "top5_accuracy": top5_acc,
        "macro_f1":      report["macro avg"]["f1-score"],
        "y_pred":        y_pred,
        "y_prob":        y_prob,
        "report":        report,
    }


def generate_evaluation_plots(results: dict, X_test: np.ndarray,
                               y_test: np.ndarray, save_dir: str = "results"):
    """Generate and save all evaluation plots for a model."""
    name = results["model_name"]
    safe = name.replace(" ", "_").lower()

    plot_confusion_matrix(
        y_test, results["y_pred"], model_name=name, top_k=20,
        save_path=os.path.join(save_dir, f"confusion_matrix_{safe}.png")
    )
    plot_full_confusion_matrix(
        y_test, results["y_pred"], model_name=name,
        save_path=os.path.join(save_dir, f"confusion_matrix_full_{safe}.png")
    )
    plot_misclassified(
        X_test, y_test, results["y_pred"], model_name=name,
        save_path=os.path.join(save_dir, f"misclassified_{safe}.png")
    )


def compare_models(results_cnn: dict, results_mobilenet: dict,
                   save_dir: str = "results"):
    """Print and plot side-by-side model comparison."""
    comparison = {
        results_cnn["model_name"]:       results_cnn,
        results_mobilenet["model_name"]: results_mobilenet,
    }

    # Metrics table
    rows = []
    for name, r in comparison.items():
        rows.append({
            "Model":           name,
            "Test Accuracy":   f"{r['test_accuracy']*100:.2f}%",
            "Top-5 Accuracy":  f"{r['top5_accuracy']*100:.2f}%",
            "Macro F1":        f"{r['macro_f1']*100:.2f}%",
            "Test Loss":       f"{r['test_loss']:.4f}",
        })

    df = pd.DataFrame(rows).set_index("Model")
    print("\n" + "═" * 65)
    print("  MODEL COMPARISON SUMMARY")
    print("═" * 65)
    print(df.to_string())
    print("═" * 65 + "\n")
    df.to_csv(os.path.join(save_dir, "model_comparison.csv"))

    # Bar chart
    plot_model_comparison(
        {name: r for name, r in comparison.items()},
        save_path=os.path.join(save_dir, "model_comparison_chart.png")
    )
    return df


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Return a DataFrame with per-class precision, recall, F1, support."""
    all_cls   = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    tgt_names = [_class_label(i) for i in all_cls]
    report = classification_report(
        y_true, y_pred,
        labels=all_cls,
        target_names=tgt_names,
        output_dict=True,
        zero_division=0
    )
    rows = []
    for i in all_cls:
        name = _class_label(i)
        if name in report:
            r = report[name]
            rows.append({
                "Class ID": i,
                "Class Name": config.CLASS_NAMES[i] if i < len(config.CLASS_NAMES) else f"Class {i}",
                "Precision": round(r["precision"], 4),
                "Recall":    round(r["recall"],    4),
                "F1-Score":  round(r["f1-score"],  4),
                "Support":   int(r["support"]),
            })
    return pd.DataFrame(rows)