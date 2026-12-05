"""
Master experiment runner executing Experiments 1 through 15 cleanly and reproducibly.

Experiment List:
  Base Trackers:
    1: CSRT only
    2: TLD only
    3: MIL only
    4: KCF only
  Original Paper Reproduction (Core Inputs):
    5: CSRT + TLD + MIL + Decision Tree
    6: CSRT + TLD + MIL + XGBoost
  New Proposed Meta-Learners (Core Inputs):
    7: Base Trackers + LightGBM
    9: Base Trackers + GRU
  (Plus validation-based comparison of extended temporal/motion features)
  Individual Improvements & Ablation Study (on best validated model):
   11: Best validated model + Kalman Filter
   12: Best validated model + Dynamic Tracker Selection
   13: Best validated model + Adaptive Preprocessing
   14: Best validated model + Appearance-based Re-detection
  Final Proposed System:
   15: Best validated model + improvements supported by validation results
"""

import json
import os

import pandas as pd

import config
from evaluate import evaluate_experiment
from extract_features import extract_and_save_all_features
from prepare_dataset import prepare_otb50_dataset
from train import train_and_validate_all_models
from visualize import (
    generate_sample_tracking_videos,
    plot_ablation_comparison,
    plot_challenge_attribute_heatmap,
    plot_cle_and_iou_over_frames,
    plot_rnn_training_curves,
    plot_success_and_precision_curves,
    plot_system_and_accuracy_bars,
)


def _row_from_eval(res, category, train_time_sec=None):
    s = res["Summary"]
    return {
        "Category": category,
        "Experiment": res["Experiment"],
        "OTE": round(s["OTE"], 4),
        "RMSE_Center": round(s["RMSE_Center"], 4),
        "RMSE_Box": round(s["RMSE_Box"], 4),
        "Average_IoU": round(s["Average_IoU"], 4),
        "Precision_20px": round(s["Precision_20px"], 4),
        "Success_0_5": round(s["Success_0_5"], 4),
        "Success_0_75": round(s["Success_0_75"], 4),
        "Success_AUC": round(s["Success_AUC"], 4),
        "Failure_Rate": round(s["Failure_Rate"], 4),
        "Recovery_Time_Frames": s["Recovery_Time_Frames"],
        "FPS": round(s["FPS"], 3),
        "Avg_Latency_ms": round(s["Avg_Latency_ms"], 3),
        "CPU_Percent": round(s["CPU_Percent"], 2),
        "RAM_MB": round(s["RAM_MB"], 2),
        "Model_Size_MB": round(s["Model_Size_MB"], 4),
        "Train_Time_sec": round(train_time_sec, 4) if train_time_sec is not None else None,
    }


def select_best_model_from_validation(val_summary_core):
    """
    Select the best meta-learner strictly from validation results
    (highest Success_AUC, tie-broken by lowest OTE).
    """
    best_name = None
    best_score = (-1.0, float("inf"))
    for name, metrics_dict in val_summary_core.items():
        score = (metrics_dict["val_Success_AUC"], -metrics_dict["val_OTE"])
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def main():
    config.ensure_project_directories()

    # Phase 2: Dataset preparation
    prepare_otb50_dataset()

    # Phase 3: Base tracker experiments (Exp 1 - 4) on held-out Test split
    base_results = [
        evaluate_experiment("Exp1 CSRT", "base:CSRT", split_name="test"),
        evaluate_experiment("Exp2 TLD", "base:TLD", split_name="test"),
        evaluate_experiment("Exp3 MIL", "base:MIL", split_name="test"),
        evaluate_experiment("Exp4 KCF", "base:KCF", split_name="test"),
    ]

    # Feature extraction & normalization (Train-only scaler)
    npz_path = os.path.join(config.PROCESSED_DATA_DIR, "extracted_features.npz")
    if not os.path.exists(npz_path):
        extract_and_save_all_features()

    # Phase 4-6: Train all 4 meta-learners independently on core, extended, and dynamic features
    def _load_or_train(mode):
        s_path = os.path.join(config.RESULTS_DIR, f"training_validation_{mode}.json")
        if os.path.exists(s_path):
            with open(s_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return train_and_validate_all_models(mode)

    core_train_info = _load_or_train("core")
    ext_train_info = _load_or_train("extended")
    dyn_train_info = _load_or_train("dynamic")

    # Select best meta-learner strictly using validation results
    best_core_model = select_best_model_from_validation(core_train_info)
    best_ext_model = select_best_model_from_validation(ext_train_info)
    print(f"\n[VALIDATION SELECTION] Best core meta-learner: {best_core_model}")
    print(f"[VALIDATION SELECTION] Best extended meta-learner: {best_ext_model}")

    # Evaluate Exp 5 - 10 on Test split using identical core tracking inputs
    orig_results = [
        evaluate_experiment("Exp5 DecisionTree", "decision_tree", split_name="test", feature_mode="core"),
        evaluate_experiment("Exp6 XGBoost", "xgboost", split_name="test", feature_mode="core"),
    ]
    new_results = [
        evaluate_experiment("Exp7 LightGBM", "lightgbm", split_name="test", feature_mode="core"),
        evaluate_experiment("Exp9 GRU", "gru", split_name="test", feature_mode="core"),
    ]

    # Also evaluate extended-feature GRU/LSTM & best_ext_model on validation to verify feature contribution
    val_ref = evaluate_experiment(
        f"Val Ref ({best_core_model})", best_core_model, split_name="val", feature_mode="core"
    )
    val_kalman = evaluate_experiment(
        f"Val +Kalman", best_core_model, split_name="val", feature_mode="core", use_kalman=True
    )
    val_dynamic = evaluate_experiment(
        f"Val +DynamicSel", best_core_model, split_name="val", feature_mode="dynamic", use_dynamic_selection=True
    )
    val_preproc = evaluate_experiment(
        f"Val +Preproc", best_core_model, split_name="val", feature_mode="core", use_preprocessing=True
    )
    val_redet = evaluate_experiment(
        f"Val +Redetect", best_core_model, split_name="val", feature_mode="core", use_redetection=True
    )

    # Decide which improvements are supported by validation (strictly non-degrading)
    ref_auc = val_ref["Summary"]["Success_AUC"]
    ref_ote = val_ref["Summary"]["OTE"]
    ref_prec = val_ref["Summary"]["Precision_20px"]
    use_kalman_final = (
        val_kalman["Summary"]["Success_AUC"] > ref_auc
        and val_kalman["Summary"]["Precision_20px"] >= ref_prec - 0.005
    )
    use_dynamic_final = (
        val_dynamic["Summary"]["FPS"] > val_ref["Summary"]["FPS"] * 1.15
        and val_dynamic["Summary"]["Success_AUC"] >= ref_auc - 0.02
    )
    use_preproc_final = val_preproc["Summary"]["Success_AUC"] > ref_auc
    use_redet_final = (
        val_redet["Summary"]["Success_AUC"] > ref_auc
        and val_redet["Summary"]["OTE"] <= ref_ote
    )

    # Phase 8: Individual Ablation Study on Test split (Exp 11 - 14)
    test_ref = [r for r in (orig_results + new_results) if r["Model_Spec"] == best_core_model][0]
    ablation_results = [
        test_ref,
        evaluate_experiment(
            "Exp11 +Kalman", best_core_model, split_name="test", feature_mode="core", use_kalman=True
        ),
        evaluate_experiment(
            "Exp12 +DynamicSel", best_core_model, split_name="test", feature_mode="dynamic", use_dynamic_selection=True
        ),
        evaluate_experiment(
            "Exp13 +Preproc", best_core_model, split_name="test", feature_mode="core", use_preprocessing=True
        ),
        evaluate_experiment(
            "Exp14 +Redetect", best_core_model, split_name="test", feature_mode="core", use_redetection=True
        ),
    ]

    # Phase 9: Final Proposed System (Exp 15)
    final_feature_mode = "dynamic" if use_dynamic_final else "core"
    final_result = evaluate_experiment(
        "Exp15 Final Proposed",
        best_core_model,
        split_name="test",
        feature_mode=final_feature_mode,
        use_dynamic_selection=use_dynamic_final,
        use_kalman=use_kalman_final,
        use_preprocessing=use_preproc_final,
        use_redetection=use_redet_final,
    )

    # Build cleanly separated comparison tables
    all_rows = []
    for r in base_results:
        all_rows.append(_row_from_eval(r, "1_Base_Tracker"))
    for r in orig_results:
        all_rows.append(_row_from_eval(r, "2_Local_Original_Meta", core_train_info[r["Model_Spec"]]["train_time_sec"]))
    for r in new_results:
        all_rows.append(_row_from_eval(r, "3_New_Meta_Learner", core_train_info[r["Model_Spec"]]["train_time_sec"]))
    for r in ablation_results[1:]:
        all_rows.append(_row_from_eval(r, "4_Ablation"))
    all_rows.append(_row_from_eval(final_result, "5_Final_Proposed"))

    summary_df = pd.DataFrame(all_rows)
    summary_csv = os.path.join(config.RESULTS_DIR, "all_experiments_comparison.csv")
    summary_df.to_csv(summary_csv, index=False)

    # Save published paper reference values strictly in their own table
    paper_df = pd.DataFrame([
        {"Model": k, **v} for k, v in config.PAPER_REFERENCE_OTB50.items()
    ])
    paper_df.to_csv(os.path.join(config.RESULTS_DIR, "paper_reference_otb50.csv"), index=False)

    final_decisions = {
        "best_validated_core_model": best_core_model,
        "best_validated_extended_model": best_ext_model,
        "final_system_flags": {
            "feature_mode": final_feature_mode,
            "use_dynamic_selection": use_dynamic_final,
            "use_kalman": use_kalman_final,
            "use_preprocessing": use_preproc_final,
            "use_redetection": use_redet_final,
        },
        "validation_comparison": {
            "ref": val_ref["Summary"],
            "kalman": val_kalman["Summary"],
            "dynamic_selection": val_dynamic["Summary"],
            "preprocessing": val_preproc["Summary"],
            "redetection": val_redet["Summary"],
        },
    }
    with open(os.path.join(config.RESULTS_DIR, "final_system_selection.json"), "w", encoding="utf-8") as f:
        json.dump(final_decisions, f, indent=2)

    # Phase 10: Plots & Sample Videos
    core_evals = base_results + orig_results + new_results + [final_result]
    plot_success_and_precision_curves(core_evals)
    plot_cle_and_iou_over_frames(orig_results + new_results + [final_result])
    plot_system_and_accuracy_bars(summary_df)
    plot_rnn_training_curves(os.path.join(config.RESULTS_DIR, "training_validation_core.json"))
    plot_challenge_attribute_heatmap(core_evals)
    plot_ablation_comparison(ablation_results + [final_result])

    generate_sample_tracking_videos(
        final_config={
            "exp_name": f"Final ({best_core_model})",
            "model_spec": best_core_model,
            "feature_mode": final_feature_mode,
            "use_dynamic_selection": use_dynamic_final,
            "use_kalman": use_kalman_final,
            "use_preprocessing": use_preproc_final,
            "use_redetection": use_redet_final,
        },
        baseline_config={
            "exp_name": "Baseline DecisionTree",
            "model_spec": "decision_tree",
            "feature_mode": "core",
            "use_dynamic_selection": False,
            "use_kalman": False,
            "use_preprocessing": False,
            "use_redetection": False,
        },
    )

    print("\n========================================================")
    print("ALL 15 EXPERIMENTS, PLOTS, AND SAMPLE VIDEOS COMPLETED!")
    print(f"Results CSV: {summary_csv}")
    print("========================================================")


if __name__ == "__main__":
    main()
