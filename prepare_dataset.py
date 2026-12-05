"""
Dataset preparation script for the OTB-50 benchmark.

Responsibilities:
1. Read sequence list from e:/OTB-dataset-main/files.txt (first 49 entries -> OTB-50).
2. Download missing sequence ZIPs from the Wayback Machine (Windows-safe, resumable).
3. Validate ZIP files and extract frames + groundtruth_rect*.txt annotations.
4. Validate image readability and bounding box coordinates.
5. Convert ground truth boxes from [x_tl, y_tl, w, h] to [x_center, y_center, w, h].
6. Attach standard OTB-50 challenge attributes (OCC, FM, MB, IV, SV, BC, DEF, OV, IPR, OPR, LR).
7. Create deterministic sequence-level train/val/test splits (zero data leakage).
8. Save manifest, split JSON, dataset exploration summary, and sample GT visualizations.
"""

import json
import os
import random
import re
import time
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import requests
from tqdm import tqdm

import config
from metrics import cwh_to_tlwh, tlwh_to_cwh

# Wayback Machine base URLs (primary snapshot from README.md, general archive fallback from download.py)
ARCHIVE_BASE_URLS = [
    "https://web.archive.org/web/20230321033248/http://cvlab.hanyang.ac.kr/tracker_benchmark/",
    "https://web.archive.org/web/http://cvlab.hanyang.ac.kr/tracker_benchmark/",
]

# Known OTB frame start offsets (1-based filename index) where img/ contains extra leading frames
OTB_FRAME_OFFSETS = {
    "David": (300, 770),
    "BlurCar1": (247, 988),
    "BlurCar3": (3, 359),
    "BlurCar4": (18, 397),
    "Board": (1, 698),
}

# Standard OTB-50 / OTB-100 challenge attributes per sequence (Wu et al., PAMI 2015)
OTB_SEQUENCE_ATTRIBUTES = {
    "Basketball": ["IV", "OCC", "DEF", "OPR", "BC"],
    "Biker": ["SV", "OCC", "MB", "FM", "OPR", "OV", "LR"],
    "Bird1": ["DEF", "FM", "OV"],
    "BlurBody": ["SV", "DEF", "MB", "FM", "IPR"],
    "BlurCar2": ["SV", "MB", "FM"],
    "BlurFace": ["MB", "FM", "IPR"],
    "BlurOwl": ["MB", "FM", "IPR"],
    "Bolt": ["OCC", "DEF", "IPR", "OPR"],
    "Box": ["IV", "SV", "OCC", "MB", "IPR", "OPR", "OV", "BC", "LR"],
    "Car1": ["IV", "SV", "MB", "FM", "BC", "LR"],
    "Car4": ["IV", "SV"],
    "CarDark": ["IV", "BC"],
    "CarScale": ["SV", "OCC", "FM", "IPR", "OPR"],
    "ClifBar": ["SV", "OCC", "MB", "FM", "IPR", "OV", "BC"],
    "Couple": ["SV", "DEF", "FM", "OPR", "BC"],
    "Crowds": ["IV", "DEF", "BC"],
    "David": ["IV", "SV", "OCC", "DEF", "MB", "IPR", "OPR"],
    "Deer": ["MB", "FM", "IPR", "BC", "LR"],
    "Diving": ["SV", "DEF", "IPR"],
    "DragonBaby": ["SV", "OCC", "MB", "FM", "IPR", "OPR", "OV"],
    "Dudek": ["SV", "OCC", "DEF", "FM", "IPR", "OPR", "OV", "BC"],
    "Football": ["OCC", "IPR", "OPR", "BC"],
    "Freeman4": ["SV", "OCC", "IPR", "OPR"],
    "Girl": ["SV", "OCC", "IPR", "OPR"],
    "Human3": ["SV", "OCC", "DEF", "OPR", "BC"],
    "Human4": ["IV", "SV", "OCC", "DEF"],
    "Human4-2": ["IV", "SV", "OCC", "DEF"],
    "Human6": ["SV", "OCC", "DEF", "FM", "OPR", "OV"],
    "Human9": ["IV", "SV", "DEF", "MB", "FM"],
    "Ironman": ["IV", "SV", "OCC", "MB", "FM", "IPR", "OPR", "OV", "BC"],
    "Jump": ["SV", "OCC", "DEF", "MB", "FM", "IPR", "OPR"],
    "Jumping": ["MB", "FM"],
    "Liquor": ["IV", "SV", "OCC", "MB", "FM", "OPR", "OV", "BC"],
    "Matrix": ["IV", "SV", "OCC", "FM", "IPR", "OPR", "BC"],
    "MotorRolling": ["IV", "SV", "MB", "FM", "IPR", "BC", "LR"],
    "Panda": ["SV", "OCC", "DEF", "IPR", "OPR", "OV", "LR"],
    "RedTeam": ["SV", "OCC", "IPR", "OPR", "LR"],
    "Shaking": ["IV", "SV", "IPR", "OPR", "BC"],
    "Singer2": ["IV", "DEF", "IPR", "OPR", "BC"],
    "Skating1": ["IV", "SV", "OCC", "DEF", "OPR", "BC"],
    "Skating2": ["SV", "OCC", "DEF", "FM", "OPR"],
    "Skating2-1": ["SV", "OCC", "DEF", "FM", "OPR"],
    "Skating2-2": ["SV", "OCC", "DEF", "FM", "OPR"],
    "Skiing": ["IV", "SV", "DEF", "IPR", "OPR"],
    "Soccer": ["IV", "SV", "OCC", "MB", "FM", "IPR", "OPR", "BC"],
    "Surfer": ["SV", "FM", "IPR", "OPR", "LR"],
    "Sylvester": ["IV", "IPR", "OPR"],
    "Tiger2": ["IV", "OCC", "DEF", "MB", "FM", "IPR", "OPR", "OV"],
    "Trellis": ["IV", "SV", "IPR", "OPR", "BC"],
    "Walking": ["SV", "OCC", "DEF"],
    "Walking2": ["SV", "OCC", "LR"],
    "Woman": ["IV", "SV", "OCC", "DEF", "MB", "FM", "OPR"],
}


def read_otb50_zip_list(files_txt_path):
    """Read the first 49 sequence ZIP paths (OTB-50) from files.txt."""
    if not os.path.exists(files_txt_path):
        raise FileNotFoundError(f"Could not find files.txt at: {files_txt_path}")

    zip_entries = []
    with open(files_txt_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            cleaned = line.strip()
            if not cleaned:
                continue
            if idx < 49:
                zip_entries.append(cleaned)
    return zip_entries


def _find_wayback_cdx_urls(rel_path, headers):
    """Query Wayback Machine CDX API for archived 200 OK snapshots of a sequence zip."""
    cdx_api = "https://web.archive.org/cdx/search/cdx"
    params = {
        "url": f"cvlab.hanyang.ac.kr/tracker_benchmark/{rel_path}",
        "output": "json",
        "filter": "statuscode:200",
        "limit": 5,
    }
    try:
        r = requests.get(cdx_api, params=params, headers=headers, timeout=20)
        if r.status_code != 200:
            return []
        rows = r.json()
        if len(rows) <= 1:
            return []
        urls = []
        for row in rows[1:]:
            ts = row[1]
            orig = row[2]
            urls.append(f"https://web.archive.org/web/{ts}id_/{orig}")
        return urls
    except Exception:
        return []


def download_zip_with_retry(rel_path, dest_zip_path, max_retries=2):
    """Download a single sequence ZIP from Wayback Machine with zip verification."""
    if os.path.exists(dest_zip_path) and zipfile.is_zipfile(dest_zip_path):
        return True

    if os.path.exists(dest_zip_path):
        os.remove(dest_zip_path)

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    candidate_urls = [ARCHIVE_BASE_URLS[0] + rel_path]

    for url in candidate_urls:
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.get(url, headers=headers, stream=True, timeout=60)
                if response.status_code == 429:
                    time.sleep(15.0 * attempt)
                    continue
                response.raise_for_status()
                tmp_path = dest_zip_path + ".part"
                with open(tmp_path, "wb") as out_f:
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            out_f.write(chunk)

                if zipfile.is_zipfile(tmp_path):
                    os.replace(tmp_path, dest_zip_path)
                    time.sleep(2.5)
                    return True
                elif os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception as err:
                if "429" in str(err) or "10061" in str(err):
                    time.sleep(15.0 * attempt)
                else:
                    time.sleep(3.0 * attempt)

    # Fallback: query Wayback CDX API for any valid snapshot timestamp
    time.sleep(2.0)
    for cdx_url in _find_wayback_cdx_urls(rel_path, headers):
        try:
            time.sleep(3.0)
            response = requests.get(cdx_url, headers=headers, stream=True, timeout=60)
            if response.status_code == 429:
                time.sleep(15.0)
                continue
            response.raise_for_status()
            tmp_path = dest_zip_path + ".part"
            with open(tmp_path, "wb") as out_f:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        out_f.write(chunk)
            if zipfile.is_zipfile(tmp_path):
                os.replace(tmp_path, dest_zip_path)
                print(f"  [CDX OK] {rel_path}", flush=True)
                return True
            elif os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            time.sleep(5.0)

    print(f"  [WARN] Failed {rel_path} after retries.", flush=True)
    return False


def extract_sequence_zip(zip_path, extract_root):
    """Extract a validated ZIP file safely into extract_root."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_file = zf.testzip()
        if bad_file is not None:
            raise ValueError(f"Corrupted entry {bad_file} inside {zip_path}")
        zf.extractall(extract_root)


def parse_groundtruth_file(gt_path):
    """
    Parse an OTB ground truth text file where each line has 4 numbers
    separated by commas, tabs, or spaces: [x_tl, y_tl, w, h].
    Returns a list of [x_center, y_center, w, h] boxes and an invalid count.
    """
    boxes_cwh = []
    invalid_count = 0

    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p for p in re.split(r"[,\s]+", stripped) if p]
            if len(parts) < 4:
                invalid_count += 1
                continue
            try:
                x_tl, y_tl, w, h = [float(parts[i]) for i in range(4)]
            except ValueError:
                invalid_count += 1
                continue

            if np.isnan(x_tl) or np.isnan(y_tl) or np.isnan(w) or np.isnan(h):
                invalid_count += 1
                boxes_cwh.append(None)
                continue

            if w <= 0 or h <= 0:
                invalid_count += 1
                boxes_cwh.append(None)
                continue

            boxes_cwh.append(tlwh_to_cwh([x_tl, y_tl, w, h]))

    return boxes_cwh, invalid_count


def find_sequence_images(img_dir, seq_base_name):
    """Find sorted image files in img_dir and apply known OTB frame offsets if needed."""
    if not os.path.isdir(img_dir):
        return []

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    image_files = sorted(
        [f for f in os.listdir(img_dir) if f.lower().endswith(valid_exts)]
    )

    if seq_base_name in OTB_FRAME_OFFSETS:
        start_num, end_num = OTB_FRAME_OFFSETS[seq_base_name]
        filtered = []
        for fname in image_files:
            stem = os.path.splitext(fname)[0]
            if stem.isdigit():
                num = int(stem)
                if start_num <= num <= end_num:
                    filtered.append(fname)
        if filtered:
            image_files = filtered

    return [os.path.join(img_dir, f) for f in image_files]


def validate_and_index_sequences(otb_root):
    """
    Scan extracted OTB50 folders, align frames with ground truth boxes,
    check image readability, and return a clean list of sequence metadata dicts.
    """
    sequences = []

    if not os.path.isdir(otb_root):
        return sequences

    for entry in sorted(os.listdir(otb_root)):
        seq_dir = os.path.join(otb_root, entry)
        if not os.path.isdir(seq_dir):
            continue

        img_dir = os.path.join(seq_dir, "img")
        if not os.path.isdir(img_dir):
            nested = os.path.join(seq_dir, entry)
            if os.path.isdir(os.path.join(nested, "img")):
                seq_dir = nested
                img_dir = os.path.join(seq_dir, "img")
            else:
                continue

        gt_candidates = []
        main_gt = os.path.join(seq_dir, "groundtruth_rect.txt")
        if os.path.isfile(main_gt):
            gt_candidates.append((entry, main_gt))
        else:
            for sub_idx in [1, 2]:
                sub_gt = os.path.join(seq_dir, f"groundtruth_rect.{sub_idx}.txt")
                if os.path.isfile(sub_gt):
                    gt_candidates.append((f"{entry}-{sub_idx}", sub_gt))

        image_paths = find_sequence_images(img_dir, entry)
        if not image_paths:
            print(f"[WARN] No images found for {entry}, skipping.")
            continue

        for seq_name, gt_path in gt_candidates:
            boxes_cwh, invalid_gt_count = parse_groundtruth_file(gt_path)
            if not boxes_cwh:
                print(f"[WARN] Empty/unreadable ground truth in {gt_path}, skipping.")
                continue

            usable_len = min(len(image_paths), len(boxes_cwh))
            aligned_imgs = []
            aligned_boxes = []
            corrupted_imgs = 0
            img_w, img_h = 0, 0

            for i in range(usable_len):
                box = boxes_cwh[i]
                img_path = image_paths[i]
                if box is None:
                    if i == 0:
                        aligned_imgs = []
                        break
                    continue

                img = cv2.imread(img_path)
                if img is None or img.size == 0:
                    corrupted_imgs += 1
                    continue

                if len(aligned_imgs) == 0:
                    img_h, img_w = img.shape[:2]

                aligned_imgs.append(img_path)
                aligned_boxes.append(box)

            if len(aligned_imgs) < 15:
                print(f"[WARN] Sequence {seq_name} has too few valid frames ({len(aligned_imgs)}), skipping.")
                continue

            attrs = OTB_SEQUENCE_ATTRIBUTES.get(
                seq_name, OTB_SEQUENCE_ATTRIBUTES.get(entry, [])
            )

            sequences.append({
                "name": seq_name,
                "base_name": entry,
                "seq_dir": seq_dir,
                "num_frames": len(aligned_imgs),
                "image_width": int(img_w),
                "image_height": int(img_h),
                "invalid_gt_count": int(invalid_gt_count),
                "corrupted_img_count": int(corrupted_imgs),
                "attributes": attrs,
                "image_paths": aligned_imgs,
                "gt_boxes_cwh": aligned_boxes,
            })

    return sequences


def create_sequence_splits(sequences, seed=config.RANDOM_SEED):
    """
    Split sequences into Train / Validation / Test at the video sequence level.
    Ensures zero frame overlap between splits and reproducible assignment.
    """
    seq_names = [s["name"] for s in sequences]
    rng = random.Random(seed)
    shuffled = list(seq_names)
    rng.shuffle(shuffled)

    total = len(shuffled)
    n_train = max(1, int(round(total * config.TRAIN_RATIO)))
    n_val = max(1, int(round(total * config.VAL_RATIO)))
    if n_train + n_val >= total:
        n_val = max(1, total - n_train - 1)

    train_names = sorted(shuffled[:n_train])
    val_names = sorted(shuffled[n_train:n_train + n_val])
    test_names = sorted(shuffled[n_train + n_val:])

    assert set(train_names).isdisjoint(val_names)
    assert set(train_names).isdisjoint(test_names)
    assert set(val_names).isdisjoint(test_names)

    return {
        "seed": seed,
        "train": train_names,
        "val": val_names,
        "test": test_names,
    }


def save_sample_visualizations(sequences, out_dir, max_samples=6):
    """Save sample first-frame and mid-frame visualizations with GT boxes."""
    os.makedirs(out_dir, exist_ok=True)
    step = max(1, len(sequences) // max_samples)
    chosen = sequences[::step][:max_samples]

    for seq in chosen:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        frame_indices = [0, min(len(seq["image_paths"]) - 1, seq["num_frames"] // 2)]

        for ax, f_idx in zip(axes, frame_indices):
            img_bgr = cv2.imread(seq["image_paths"][f_idx])
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            x_tl, y_tl, w, h = cwh_to_tlwh(seq["gt_boxes_cwh"][f_idx])

            ax.imshow(img_rgb)
            rect = plt.Rectangle(
                (x_tl, y_tl), w, h, fill=False, edgecolor="lime", linewidth=2
            )
            ax.add_patch(rect)
            ax.set_title(f"{seq['name']} - Frame {f_idx + 1}")
            ax.axis("off")

        plt.tight_layout()
        save_path = os.path.join(out_dir, f"gt_sample_{seq['name']}.png")
        plt.savefig(save_path, dpi=120)
        plt.close(fig)


def prepare_otb50_dataset(force_redownload=False):
    """Main entry point to download, validate, explore, and split OTB-50."""
    config.ensure_project_directories()
    manifest_path = os.path.join(config.PROCESSED_DATA_DIR, "dataset_manifest.json")
    splits_path = os.path.join(config.PROCESSED_DATA_DIR, "splits.json")

    if (
        not force_redownload
        and os.path.exists(manifest_path)
        and os.path.exists(splits_path)
    ):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if len(manifest) >= 35:
            print(f"[INFO] Valid dataset manifest found ({len(manifest)} sequences). Skipping download.")
            return manifest_path, splits_path

    files_txt_path = os.path.join(config.OTB_REPO_DIR, "files.txt")
    zip_entries = read_otb50_zip_list(files_txt_path)
    zip_dir = os.path.join(config.DATA_DIR, "OTB50_zips")
    os.makedirs(zip_dir, exist_ok=True)

    print(f"Downloading and extracting {len(zip_entries)} OTB-50 sequence archives...")
    failed_downloads = []

    for rel_path in tqdm(zip_entries, desc="OTB-50 Download & Extract"):
        zip_name = os.path.basename(rel_path)
        seq_folder_name = os.path.splitext(zip_name)[0]
        dest_zip_path = os.path.join(zip_dir, zip_name)
        expected_seq_dir = os.path.join(config.OTB50_DIR, seq_folder_name)

        if not os.path.isdir(expected_seq_dir):
            ok = download_zip_with_retry(rel_path, dest_zip_path)
            if not ok:
                failed_downloads.append(zip_name)
                continue
            try:
                extract_sequence_zip(dest_zip_path, config.OTB50_DIR)
            except Exception as err:
                print(f"  [WARN] Extraction error for {zip_name}: {err}")
                failed_downloads.append(zip_name)

    if failed_downloads:
        print(f"[WARN] Failed sequences ({len(failed_downloads)}): {failed_downloads}")

    print("Validating extracted frames and ground truth annotations...")
    sequences = validate_and_index_sequences(config.OTB50_DIR)
    if not sequences:
        raise RuntimeError("No valid OTB-50 sequences were found after preparation.")

    splits = create_sequence_splits(sequences, seed=config.RANDOM_SEED)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(sequences, f, indent=2)
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    total_frames = sum(s["num_frames"] for s in sequences)
    attr_counts = {attr: 0 for attr in config.OTB_CHALLENGE_ATTRIBUTES}
    for s in sequences:
        for attr in s["attributes"]:
            if attr in attr_counts:
                attr_counts[attr] += 1

    summary = {
        "total_sequences": len(sequences),
        "total_frames": total_frames,
        "train_sequences": len(splits["train"]),
        "val_sequences": len(splits["val"]),
        "test_sequences": len(splits["test"]),
        "attribute_sequence_counts": attr_counts,
        "failed_downloads": failed_downloads,
    }
    summary_path = os.path.join(config.PROCESSED_DATA_DIR, "dataset_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    sample_dir = os.path.join(config.FIGURES_DIR, "sample_gt_frames")
    save_sample_visualizations(sequences, sample_dir)

    print(f"[DONE] Prepared {len(sequences)} sequences ({total_frames} frames).")
    print(f"       Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")
    return manifest_path, splits_path


if __name__ == "__main__":
    prepare_otb50_dataset()
