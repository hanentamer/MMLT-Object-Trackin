"""
Evaluation script for any tracker or meta-learner configuration on the OTB-50 splits.

Computes:
- Overall metrics on the selected split (Average IoU, OTE, RMSE, Precision@20px,
  Success@0.5, Success@0.75, Success AUC, Failure Rate, Recovery Time)
- System metrics (FPS, Average Inference Latency ms, CPU%, RAM MB, Model Size MB)
- Per-challenge OTB-50 attribute breakdown (OCC, FM, MB, IV, SV, BC, DEF, OV, IPR, OPR, LR)
- Curve data for Success Plot, Precision Plot, and per-frame CLE/IoU plots.
"""

import json
import os

import numpy as np
from tqdm import tqdm

import config
from metrics import compute_recovery_time, compute_sequence_metrics
from run_tracking import load_meta_learner_bundle, run_pipeline_on_sequence


def load_split_sequences(split_name="test"):
    """Load sequence dictionaries for the requested split ('train', 'val', or 'test')."""
    manifest_path = os.path.join(config.PROCESSED_DATA_DIR, "dataset_manifest.json")
    splits_path = os.path.join(config.PROCESSED_DATA_DIR, "splits.json")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    allowed = set(splits[split_name])
    return [s for s in manifest if s["name"] in allowed]


def evaluate_experiment(
    exp_name,
    model_spec,
    split_name="test",
    feature_mode="core",
    use_dynamic_selection=False,
    use_kalman=False,
    use_preprocessing=False,
    use_redetection=False,
    force_recompute=False,
):
    """
    Run online tracking evaluation for one experiment configuration on all sequences
    in split_name, and cache the full JSON result in results/.
    """
    config.ensure_project_directories()
    safe_name = exp_name.lower().replace(" ", "_").replace("+", "plus").replace("/", "_")
    out_json = os.path.join(config.RESULTS_DIR, f"eval_{split_name}_{safe_name}.json")

    if not force_recompute and os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            print(f"[INFO] Loaded cached result for '{exp_name}' ({split_name})")
            return json.load(f)

    sequences = load_split_sequences(split_name)
    bundle = None
    if not model_spec.startswith("base:"):
        bundle = load_meta_learner_bundle(model_spec, feature_mode=feature_mode)

    all_preds = []
    all_gts = []
    all_failures = []
    seq_summaries = []
    fps_list = []
    latency_list = []
    cpu_list = []
    ram_list = []
    recovery_times = []
    model_size_mb = 0.0

    # Accumulators per OTB-50 challenge attribute
    attr_buckets = {attr: {"preds": [], "gts": [], "failures": []} for attr in config.OTB_CHALLENGE_ATTRIBUTES}

    print(f"\nEvaluating [{exp_name}] on {split_name} split ({len(sequences)} sequences)...")
    for seq in tqdm(sequences, desc=exp_name):
        res = run_pipeline_on_sequence(
            image_paths=seq["image_paths"],
            init_box_cwh=seq["gt_boxes_cwh"][0],
            model_spec=model_spec,
            feature_mode=feature_mode,
            use_dynamic_selection=use_dynamic_selection,
            use_kalman=use_kalman,
            use_preprocessing=use_preprocessing,
            use_redetection=use_redetection,
            bundle=bundle,
            display_name=exp_name,
        )

        seq_m = compute_sequence_metrics(
            res["pred_boxes"], seq["gt_boxes_cwh"], failure_flags=res["failures"]
        )
        rec_time = compute_recovery_time(seq_m["ious"])
        if rec_time is not None:
            recovery_times.append(rec_time)

        all_preds.extend(res["pred_boxes"])
        all_gts.extend(seq["gt_boxes_cwh"])
        all_failures.extend(res["failures"])

        fps_list.append(res["fps"])
        latency_list.append(res["avg_latency_ms"])
        cpu_list.append(res["avg_cpu_percent"])
        ram_list.append(res["avg_ram_mb"])
        model_size_mb = res.get("model_size_mb", 0.0)

        for attr in seq["attributes"]:
            if attr in attr_buckets:
                attr_buckets[attr]["preds"].extend(res["pred_boxes"])
                attr_buckets[attr]["gts"].extend(seq["gt_boxes_cwh"])
                attr_buckets[attr]["failures"].extend(res["failures"])

        seq_summaries.append({
            "sequence": seq["name"],
            "attributes": seq["attributes"],
            "num_frames": seq["num_frames"],
            "OTE": seq_m["OTE"],
            "Average_IoU": seq_m["Average_IoU"],
            "Precision_20px": seq_m["Precision_20px"],
            "Success_0_5": seq_m["Success_0_5"],
            "Success_AUC": seq_m["Success_AUC"],
            "FPS": res["fps"],
            "Latency_ms": res["avg_latency_ms"],
            "Failure_Rate": seq_m["Failure_Rate"],
        })

    overall_m = compute_sequence_metrics(all_preds, all_gts, failure_flags=all_failures)

    # Challenge-level breakdown
    attribute_metrics = {}
    for attr, bucket in attr_buckets.items():
        if bucket["preds"]:
            am = compute_sequence_metrics(
                bucket["preds"], bucket["gts"], failure_flags=bucket["failures"]
            )
            attribute_metrics[attr] = {
                "Num_Frames": am["Num_Frames"],
                "OTE": am["OTE"],
                "Average_IoU": am["Average_IoU"],
                "Precision_20px": am["Precision_20px"],
                "Success_0_5": am["Success_0_5"],
                "Success_AUC": am["Success_AUC"],
            }

    result_obj = {
        "Experiment": exp_name,
        "Split": split_name,
        "Model_Spec": model_spec,
        "Feature_Mode": feature_mode,
        "Flags": {
            "dynamic_selection": use_dynamic_selection,
            "kalman": use_kalman,
            "preprocessing": use_preprocessing,
            "redetection": use_redetection,
        },
        "Summary": {
            "Num_Frames": overall_m["Num_Frames"],
            "Average_IoU": overall_m["Average_IoU"],
            "OTE": overall_m["OTE"],
            "RMSE_Center": overall_m["RMSE_Center"],
            "RMSE_Box": overall_m["RMSE_Box"],
            "Precision_20px": overall_m["Precision_20px"],
            "Success_0_5": overall_m["Success_0_5"],
            "Success_0_75": overall_m["Success_0_75"],
            "Success_AUC": overall_m["Success_AUC"],
            "Failure_Rate": overall_m["Failure_Rate"],
            "Recovery_Time_Frames": float(np.mean(recovery_times)) if recovery_times else None,
            "FPS": float(np.mean(fps_list)),
            "Avg_Latency_ms": float(np.mean(latency_list)),
            "CPU_Percent": float(np.mean(cpu_list)),
            "RAM_MB": float(np.mean(ram_list)),
            "Model_Size_MB": float(model_size_mb),
        },
        "Curves": {
            "iou_thresholds": overall_m["iou_thresholds"],
            "success_curve": overall_m["success_curve"],
            "cle_thresholds": overall_m["cle_thresholds"],
            "precision_curve": overall_m["precision_curve"],
            "sample_ious": overall_m["ious"][:500],
            "sample_cles": overall_m["cles"][:500],
        },
        "Attributes": attribute_metrics,
        "Per_Sequence": seq_summaries,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result_obj, f, indent=2)

    s = result_obj["Summary"]
    print(
        f"  -> {exp_name}: OTE={s['OTE']:.2f}px | Prec@20={s['Precision_20px']:.3f} | "
        f"SR@0.5={s['Success_0_5']:.3f} | AUC={s['Success_AUC']:.3f} | FPS={s['FPS']:.2f}"
    )
    return result_obj
