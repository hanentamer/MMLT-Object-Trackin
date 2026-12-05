"""
Dynamic Tracker Selection manager for speed optimization.

Instead of running CSRT + TLD + MIL on every single frame:
1. Uses fast KCF during stable tracking conditions.
2. Activates CSRT when KCF confidence drops below LOW_CONFIDENCE_THRESHOLD or fails.
3. Activates TLD and MIL when CSRT is also uncertain or during periodic reliability checks.
4. Re-initializes inactive trackers from the current best estimate before using them.
5. Records which trackers were active on each frame (availability indicators).
"""

import config
from trackers.base_trackers import (
    create_tracker_state,
    reinitialize_tracker_state,
    update_tracker_state,
)


def create_dynamic_tracker_pool(first_frame, init_box_cwh, tracker_names=None):
    """
    Create tracker pool containing KCF, CSRT, TLD, and MIL.
    All trackers are initialized cleanly on frame 0.
    """
    if tracker_names is None:
        tracker_names = config.ALL_BASE_TRACKERS

    pool = {}
    for name in tracker_names:
        pool[name] = create_tracker_state(name, first_frame, init_box_cwh)

    return {
        "pool": pool,
        "last_best_box": [float(v) for v in init_box_cwh],
        "frame_count": 0,
        "activation_log": [],
    }


def step_dynamic_trackers(
    manager,
    frame,
    prev_output_box,
    low_conf_threshold=config.LOW_CONFIDENCE_THRESHOLD,
    periodic_interval=config.PERIODIC_CHECK_INTERVAL,
    use_dynamic_selection=True,
):
    """
    Run trackers for one frame.

    If use_dynamic_selection is False:
        Runs all core trackers (CSRT, TLD, MIL) on every frame (MMLT baseline).
    If use_dynamic_selection is True:
        Runs KCF first; escalates to CSRT and/or TLD+MIL when confidence is low
        or on periodic reliability check frames.

    Returns:
        dict with per-tracker outputs, availability dict, and active_trackers list.
    """
    manager["frame_count"] += 1
    frame_idx = manager["frame_count"]
    pool = manager["pool"]
    ref_box = prev_output_box if prev_output_box is not None else manager["last_best_box"]

    outputs = {}
    availability = {}
    active_list = []

    if not use_dynamic_selection:
        # Standard MMLT mode: run CSRT, TLD, MIL on every frame
        for name in config.CORE_BASE_TRACKERS:
            if name in pool:
                res = update_tracker_state(pool[name], frame)
                outputs[name] = res
                availability[name] = 1.0
                active_list.append(name)
        if "KCF" in pool:
            outputs["KCF"] = {
                "box_cwh": list(ref_box),
                "success": False,
                "confidence": 0.0,
                "latency_sec": 0.0,
                "fps": 0.0,
            }
            availability["KCF"] = 0.0
    else:
        is_periodic_check = (frame_idx % periodic_interval == 0)

        # Step 1: Always run fast KCF first
        kcf_state = pool["KCF"]
        if not kcf_state["active"]:
            reinitialize_tracker_state(kcf_state, frame, ref_box)
        kcf_res = update_tracker_state(kcf_state, frame)
        outputs["KCF"] = kcf_res
        availability["KCF"] = 1.0
        active_list.append("KCF")

        need_csrt = (not kcf_res["success"]) or (kcf_res["confidence"] < low_conf_threshold) or is_periodic_check

        # Step 2: Activate CSRT if KCF is uncertain or periodic check
        if need_csrt:
            csrt_state = pool["CSRT"]
            if not csrt_state["active"]:
                reinitialize_tracker_state(csrt_state, frame, ref_box)
            csrt_res = update_tracker_state(csrt_state, frame)
            outputs["CSRT"] = csrt_res
            availability["CSRT"] = 1.0
            active_list.append("CSRT")
        else:
            pool["CSRT"]["active"] = False
            outputs["CSRT"] = {
                "box_cwh": list(kcf_res["box_cwh"]),
                "success": False,
                "confidence": 0.0,
                "latency_sec": 0.0,
                "fps": 0.0,
            }
            availability["CSRT"] = 0.0

        # Step 3: Activate TLD and MIL if CSRT was needed and still uncertain (or periodic check)
        need_backup = is_periodic_check or (
            need_csrt and (not outputs["CSRT"]["success"] or outputs["CSRT"]["confidence"] < low_conf_threshold)
        )

        for name in ["TLD", "MIL"]:
            if need_backup:
                st = pool[name]
                if not st["active"]:
                    reinitialize_tracker_state(st, frame, ref_box)
                res = update_tracker_state(st, frame)
                outputs[name] = res
                availability[name] = 1.0
                active_list.append(name)
            else:
                pool[name]["active"] = False
                # Fill stale prediction with the best active estimate and availability=0
                fallback_box = (
                    outputs["CSRT"]["box_cwh"]
                    if availability.get("CSRT", 0.0) > 0.5
                    else kcf_res["box_cwh"]
                )
                outputs[name] = {
                    "box_cwh": list(fallback_box),
                    "success": False,
                    "confidence": 0.0,
                    "latency_sec": 0.0,
                    "fps": 0.0,
                }
                availability[name] = 0.0

    manager["activation_log"].append(active_list)
    return {
        "outputs": outputs,
        "availability": availability,
        "active_trackers": active_list,
    }
