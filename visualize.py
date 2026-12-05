"""
Visualization generator for all required research plots and sample tracking videos.

Generates:
1. Success Plot (IoU threshold vs Success Rate)
2. Precision Plot (Location Error threshold vs Precision)
3. Center Location Error over frames
4. IoU over frames
5. FPS Comparison
6. OTE Comparison
7. Inference Latency Comparison
8. CPU Usage Comparison
9. RAM Usage Comparison
10. Model Size Comparison
11. Training & Validation Loss curves for GRU and LSTM
12. Tracking Challenge Performance heatmap / grouped bars
13. Ablation Study Comparison
14. Accuracy (Success AUC) vs Speed (FPS) Trade-off
15. Sample annotated tracking videos (success, failure, occlusion, recovery)
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from evaluate import load_split_sequences
from run_tracking import load_meta_learner_bundle, run_pipeline_on_sequence


def _save_fig(fig, filename):
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    path = os.path.join(config.FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_success_and_precision_curves(eval_results):
    """Plot OTB Success Plot and Precision Plot across evaluated models."""
    # 1. Success Plot
    fig, ax = plt.subplots(figsize=(9, 6))
    for res in eval_results:
        c = res["Curves"]
        auc = res["Summary"]["Success_AUC"]
        ax.plot(c["iou_thresholds"], c["success_curve"], linewidth=2, label=f"{res['Experiment']} [{auc:.3f}]")
    ax.set_title("OTB-50 Test Split - Success Plot")
    ax.set_xlabel("Overlap (IoU) Threshold")
    ax.set_ylabel("Success Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    _save_fig(fig, "success_plot.png")

    # 2. Precision Plot
    fig, ax = plt.subplots(figsize=(9, 6))
    for res in eval_results:
        c = res["Curves"]
        p20 = res["Summary"]["Precision_20px"]
        ax.plot(c["cle_thresholds"], c["precision_curve"], linewidth=2, label=f"{res['Experiment']} [{p20:.3f}]")
    ax.axvline(20.0, color="gray", linestyle=":", label="20px Threshold")
    ax.set_title("OTB-50 Test Split - Precision Plot")
    ax.set_xlabel("Center Location Error Threshold (pixels)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    _save_fig(fig, "precision_plot.png")


def plot_cle_and_iou_over_frames(eval_results, max_frames=350):
    """Plot Center Location Error and IoU across test frames for key models."""
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    fig2, ax2 = plt.subplots(figsize=(10, 5))

    for res in eval_results:
        cles = res["Curves"]["sample_cles"][:max_frames]
        ious = res["Curves"]["sample_ious"][:max_frames]
        frames = np.arange(1, len(cles) + 1)
        ax1.plot(frames, cles, linewidth=1.4, label=res["Experiment"])
        ax2.plot(frames, ious, linewidth=1.4, label=res["Experiment"])

    ax1.set_title("Center Location Error (CLE) Over Test Frames")
    ax1.set_xlabel("Frame Index")
    ax1.set_ylabel("Center Location Error (px)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(fontsize=8)
    _save_fig(fig1, "center_location_error_plot.png")

    ax2.set_title("Intersection over Union (IoU) Over Test Frames")
    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("IoU")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.4)
    ax2.legend(fontsize=8)
    _save_fig(fig2, "iou_over_frames_plot.png")


def _plot_bar_metric(df, metric_col, title, ylabel, filename, color="steelblue"):
    fig, ax = plt.subplots(figsize=(10, 5))
    names = df["Experiment"].tolist()
    vals = df[metric_col].tolist()
    bars = ax.bar(names, vals, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, filename)


def plot_system_and_accuracy_bars(summary_df):
    """Plot FPS, OTE, Latency, CPU, RAM, Model Size, and Accuracy vs Speed trade-off."""
    _plot_bar_metric(summary_df, "FPS", "Tracking Speed Comparison (FPS)", "FPS (higher is better)", "fps_comparison.png", "#2b8cbe")
    _plot_bar_metric(summary_df, "OTE", "Object Tracking Error (OTE) Comparison", "OTE in pixels (lower is better)", "ote_comparison.png", "#e34a33")
    _plot_bar_metric(summary_df, "Avg_Latency_ms", "Average Inference Latency per Frame", "Latency (ms)", "latency_comparison.png", "#8856a7")
    _plot_bar_metric(summary_df, "CPU_Percent", "Average CPU Usage Comparison", "CPU (%)", "cpu_usage_comparison.png", "#43a2ca")
    _plot_bar_metric(summary_df, "RAM_MB", "Average RAM Usage Comparison", "RAM (MB)", "ram_usage_comparison.png", "#7bccc4")
    _plot_bar_metric(summary_df, "Model_Size_MB", "Saved Model Size Comparison", "Model Size (MB)", "model_size_comparison.png", "#fdbb84")

    # Accuracy vs Speed Trade-off scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    for _, row in summary_df.iterrows():
        ax.scatter(row["FPS"], row["Success_AUC"], s=90)
        ax.annotate(row["Experiment"], (row["FPS"], row["Success_AUC"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axvline(30.0, color="green", linestyle="--", label="Real-time Target (30 FPS)")
    ax.set_title("Accuracy (Success AUC) vs. Speed (FPS) Trade-off")
    ax.set_xlabel("Speed (FPS)")
    ax.set_ylabel("Success Plot AUC")
    ax.grid(True, alpha=0.4)
    ax.legend()
    _save_fig(fig, "accuracy_vs_speed_tradeoff.png")


def plot_rnn_training_curves(training_json_path):
    """Plot training and validation MSE loss curve for GRU."""
    if not os.path.exists(training_json_path):
        return
    with open(training_json_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    if "gru" in info and "history" in info["gru"]:
        hist = info["gru"]["history"]
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], label="Train MSE")
        ax.plot(epochs, hist["val_loss"], label="Val MSE")
        ax.set_title("GRU Training & Validation Loss Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalized MSE Loss")
        ax.grid(True, alpha=0.4)
        ax.legend()
    _save_fig(fig, "gru_loss_curve.png")


def plot_challenge_attribute_heatmap(eval_results):
    """Plot Success AUC across OTB-50 challenge attributes for each evaluated model."""
    attrs = config.OTB_CHALLENGE_ATTRIBUTES
    rows = []
    model_names = []
    for res in eval_results:
        model_names.append(res["Experiment"])
        row = [res["Attributes"].get(a, {}).get("Success_AUC", np.nan) for a in attrs]
        rows.append(row)

    mat = np.asarray(rows, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(12, max(4, 0.5 * len(model_names) + 2)))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(attrs)))
    ax.set_xticklabels(attrs)
    ax.set_yticks(np.arange(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=8)
    ax.set_title("Success AUC Across OTB-50 Tracking Challenge Attributes")
    plt.colorbar(im, ax=ax, label="Success AUC")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=7)

    _save_fig(fig, "challenge_performance_heatmap.png")


def plot_ablation_comparison(ablation_results):
    """Plot ablation comparison of OTE, Success AUC, and FPS."""
    if not ablation_results:
        return
    df = pd.DataFrame([{"Experiment": r["Experiment"], **r["Summary"]} for r in ablation_results])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col, title in zip(
        axes,
        ["Success_AUC", "OTE", "FPS"],
        ["Ablation: Success AUC (↑)", "Ablation: OTE px (↓)", "Ablation: FPS (↑)"],
    ):
        ax.bar(df["Experiment"], df[col], color="#3182bd")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, axis="y", alpha=0.4)
    _save_fig(fig, "ablation_study_comparison.png")


def generate_sample_tracking_videos(final_config, baseline_config):
    """
    Render sample MP4 tracking videos on representative test sequences
    (covering occlusion, fast motion, and general tracking).
    """
    test_seqs = load_split_sequences("test")
    if not test_seqs:
        return []

    # Pick up to 3 representative sequences (prefer OCC / FM if present)
    chosen = []
    for attr in ["OCC", "FM", "IV"]:
        for s in test_seqs:
            if attr in s["attributes"] and s not in chosen:
                chosen.append(s)
                break
    for s in test_seqs:
        if len(chosen) >= 3:
            break
        if s not in chosen:
            chosen.append(s)

    generated_paths = []
    for seq in chosen:
        for label, cfg in [("baseline_dt", baseline_config), ("final_system", final_config)]:
            bundle = load_meta_learner_bundle(cfg["model_spec"], feature_mode=cfg["feature_mode"])
            out_path = os.path.join(config.OUTPUT_VIDEOS_DIR, f"{seq['name']}_{label}.mp4")
            run_pipeline_on_sequence(
                image_paths=seq["image_paths"],
                init_box_cwh=seq["gt_boxes_cwh"][0],
                model_spec=cfg["model_spec"],
                feature_mode=cfg["feature_mode"],
                use_dynamic_selection=cfg["use_dynamic_selection"],
                use_kalman=cfg["use_kalman"],
                use_preprocessing=cfg["use_preprocessing"],
                use_redetection=cfg["use_redetection"],
                bundle=bundle,
                save_video_path=out_path,
                gt_boxes_for_video=seq["gt_boxes_cwh"],
                display_name=cfg["exp_name"],
            )
            generated_paths.append(out_path)

    return generated_paths
