"""
Day 16 · Track A · Small-Person Missed-Detection Mining PoC
===========================================================
Two-phase leak-free experiment runner:
  Phase 1 (BLIND): Select K=20 images from the unlabeled candidate pool (n=169)
      using:
        - baseline : Uniform random sampling (seed=16)
        - proposed : Teacher-Student + Near-Threshold Small-Person Disagreement
                     score = 0.70 * s_teacher(yolo26m@640) + 0.30 * s_base_low(yolo26n@640)
                     calibrated exclusively on the separate dev split (n=31).
      Locks rankings to results/pool_rankings_locked.json BEFORE any pool GT is read.
  Phase 2 (VERIFY): Unlocks COCO val2017 ground-truth annotations ONLY after
      Phase 1 rankings are persisted, verifies every selected image against the
      pre-specified target failure rule, computes exact statistics, and exports
      data_manifest.csv, evidence/selected.csv, and results/experiment_summary.json.
"""

import argparse
import collections
import csv
import hashlib
import json
import math
import random
import zipfile
from datetime import date
from pathlib import Path

from PIL import Image
import imagehash
from scipy.stats import fisher_exact
from ultralytics import YOLO


# Creative Commons licenses permitting non-commercial educational lab use + derivative box overlays
# Excludes 3 (CC BY-NC-ND 2.0) and 6 (CC BY-ND 2.0) due to NoDerivs restriction.
NON_ND_LICENSE_IDS = {1, 2, 4, 5, 7, 8}

# Locked protocol hyperparameters (calibrated strictly on dev split, n=31)
BASE_CONF_THR = 0.30
BASE_LOW_CONF_MIN = 0.05
TEACHER_CONF_MIN = 0.10
IOU_MATCH_THR = 0.50
SMALL_GT_HEIGHT_PX = 32.0
SMALL_CAND_HEIGHT_PX = 36.0
W_TEACHER = 0.70
W_BASE_LOW = 0.30
BUDGET_K = 20
BASELINE_SEED = 16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-9)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def run_person_detector(model: YOLO, img_path: Path, conf: float, imgsz: int = 640, device=0):
    res = model.predict(
        str(img_path), conf=conf, imgsz=imgsz, classes=[0], verbose=False, device=device
    )[0]
    dets = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for b, c in zip(xyxy, confs):
            dets.append(([round(float(v), 2) for v in b.tolist()], round(float(c), 4)))
    return dets


def unmatched_small_candidates(cands, base_boxes, h_max: float, iou_thr: float):
    out = []
    for b, c in cands:
        h = b[3] - b[1]
        if h < h_max and all(box_iou(b, pb) < iou_thr for pb in base_boxes):
            out.append({"box": b, "conf": c, "height_px": round(h, 2)})
    out.sort(key=lambda x: x["conf"], reverse=True)
    return out


def load_image_metadata_only(ann_zip: Path):
    """Phase 1 helper: reads ONLY image/license metadata, NEVER reads annotations."""
    with zipfile.ZipFile(ann_zip) as zf:
        raw = json.loads(zf.read("annotations/instances_val2017.json"))
    licenses = {l["id"]: l for l in raw["licenses"]}
    images = {im["id"]: im for im in raw["images"]}
    return licenses, images


def load_person_ground_truth(ann_zip: Path):
    """Phase 2 helper: called ONLY AFTER candidate selections are locked on disk."""
    with zipfile.ZipFile(ann_zip) as zf:
        raw = json.loads(zf.read("annotations/instances_val2017.json"))
    gt_noncrowd = collections.defaultdict(list)
    gt_crowd = collections.defaultdict(list)
    for a in raw["annotations"]:
        if a["category_id"] == 1:
            x, y, w, h = a["bbox"]
            box = [round(float(x), 2), round(float(y), 2), round(float(x + w), 2), round(float(y + h), 2)]
            if a["iscrowd"] == 0:
                gt_noncrowd[a["image_id"]].append(box)
            else:
                gt_crowd[a["image_id"]].append(box)
    return gt_noncrowd, gt_crowd


def build_sample_id(coco_id: int) -> str:
    return f"coco-{coco_id:012d}"


def main():
    parser = argparse.ArgumentParser(description="Day 16 Track A leak-free experiment runner")
    parser.add_argument(
        "--ann-zip",
        default=r"d:\VisualCode\K5-L23-DAY10-NHOM012-Release\data_source\cache\annotations_trainval2017.zip",
    )
    parser.add_argument(
        "--dev-dir",
        default=r"d:\VisualCode\K5-L23-DAY10-NHOM012-Release\data_source\coco250_calib\images\train2017",
    )
    parser.add_argument(
        "--pool-dir",
        default=r"d:\VisualCode\K5-L23-DAY10-NHOM012-Release\data_source\coco250\images\train2017",
    )
    parser.add_argument(
        "--model-dir",
        default=r"d:\VisualCode\K5-L2-DAY08-2A202603073-NguyenTruongGiang-AIPrelabel\models",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent),
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--audit-date", default="2026-11-30")
    parser.add_argument("--auditor", default="NguyenTruongGiang-2A202603073")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "evidence").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    device = 0 if args.device == "0" else args.device

    # =========================================================================
    # PHASE 1: RIGHTS AUDIT, SCENE DEDUP CHECK, AND BLIND SELECTION (NO GT!)
    # =========================================================================
    licenses, img_meta = load_image_metadata_only(Path(args.ann_zip))

    dev_paths = sorted(Path(args.dev_dir).glob("*.jpg"))
    pool_paths = sorted(Path(args.pool_dir).glob("*.jpg"))

    manifest_rows = []
    active_pool = []  # (coco_id, sample_id, path)
    active_dev = []
    phash_records = []

    for split_role, paths in [("dev", dev_paths), ("pool", pool_paths)]:
        for p in paths:
            cid = int(p.stem)
            sid = build_sample_id(cid)
            im = img_meta[cid]
            lic = licenses[im["license"]]
            lic_id = im["license"]
            is_allowed = lic_id in NON_ND_LICENSE_IDS

            role = split_role if is_allowed else "excluded"
            rights_status = "allowed" if is_allowed else "review"
            share_allowed = "yes" if is_allowed else "no"
            group_id = f"scene-{sid}" if is_allowed else "unknown"
            source_url = im.get("flickr_url") or im.get("coco_url") or ""
            lic_ref = f"{lic['name']} ({lic['url']})"

            if is_allowed:
                ph = imagehash.phash(Image.open(p))
                phash_records.append((sid, role, ph))
                if split_role == "pool":
                    active_pool.append((cid, sid, p))
                else:
                    active_dev.append((cid, sid, p))

            manifest_rows.append(
                {
                    "sample_id": sid,
                    "source_name": "COCO 2017 Validation",
                    "source_url": source_url,
                    "source_version": "val2017",
                    "source_item_id": str(cid),
                    "access_date": args.audit_date,
                    "license_ref": lic_ref,
                    "rights_status": rights_status,
                    "approved_use": "lab",
                    "rights_checked_on": args.audit_date,
                    "rights_checked_by": args.auditor,
                    "share_allowed": share_allowed,
                    "transformations": "none",
                    "checksum": sha256_file(p),
                    "role": role,
                    "group_id": group_id,
                }
            )

    # Verify pairwise pHash scene separation across all active dev + pool images
    min_phash_dist = 64
    close_pairs = []
    for i in range(len(phash_records)):
        for j in range(i + 1, len(phash_records)):
            d = int(phash_records[i][2] - phash_records[j][2])
            if d < min_phash_dist:
                min_phash_dist = d
            if d <= 12:
                close_pairs.append((phash_records[i][0], phash_records[j][0], d))
    print(
        f"[Phase 1] Audited {len(manifest_rows)} images: "
        f"dev={len(active_dev)}, pool={len(active_pool)}, excluded={len(manifest_rows)-len(active_dev)-len(active_pool)}"
    )
    print(f"[Phase 1] Pairwise pHash check (n={len(phash_records)}): min_dist={min_phash_dist}, close(<=12)={len(close_pairs)}")

    # Sort pool deterministically by sample_id before baseline & proposed execution
    active_pool.sort(key=lambda t: t[1])
    pool_sids = [t[1] for t in active_pool]

    # 1A. Baseline: Uniform random sampling without replacement (seed=16)
    rng = random.Random(BASELINE_SEED)
    baseline_selected_sids = rng.sample(pool_sids, BUDGET_K)

    # 1B. Proposed: Teacher-Student + Base Near-Threshold Small-Person Disagreement (BLIND)
    base_weights = Path(args.model_dir) / "yolo26n.pt"
    teacher_weights = Path(args.model_dir) / "yolo26m.pt"
    base_model = YOLO(str(base_weights) if base_weights.exists() else "yolo26n.pt")
    teacher_model = YOLO(str(teacher_weights) if teacher_weights.exists() else "yolo26m.pt")

    pool_blind_scores = {}
    for cid, sid, path in active_pool:
        base_all = run_person_detector(base_model, path, conf=BASE_LOW_CONF_MIN, imgsz=640, device=device)
        base_det = [(b, c) for b, c in base_all if c >= BASE_CONF_THR]
        base_boxes = [b for b, _ in base_det]
        base_low = [(b, c) for b, c in base_all if c < BASE_CONF_THR]

        teacher_all = run_person_detector(teacher_model, path, conf=TEACHER_CONF_MIN, imgsz=640, device=device)

        teacher_unmatched = unmatched_small_candidates(
            teacher_all, base_boxes, h_max=SMALL_CAND_HEIGHT_PX, iou_thr=IOU_MATCH_THR
        )
        base_low_unmatched = unmatched_small_candidates(
            base_low, base_boxes, h_max=SMALL_CAND_HEIGHT_PX, iou_thr=IOU_MATCH_THR
        )

        s_teacher = teacher_unmatched[0]["conf"] if teacher_unmatched else 0.0
        s_low = base_low_unmatched[0]["conf"] if base_low_unmatched else 0.0
        score = round(W_TEACHER * s_teacher + W_BASE_LOW * s_low, 6)

        pool_blind_scores[sid] = {
            "sample_id": sid,
            "coco_id": cid,
            "file": path.name,
            "width": img_meta[cid]["width"],
            "height": img_meta[cid]["height"],
            "base_det": [{"box": b, "conf": c} for b, c in base_det],
            "teacher_unmatched_small": teacher_unmatched,
            "base_low_unmatched_small": base_low_unmatched,
            "s_teacher": round(s_teacher, 4),
            "s_base_low": round(s_low, 4),
            "score": score,
        }

    # Deterministic ranking (higher score first, tie-break by s_teacher, s_base_low, then sample_id asc)
    ranked_pool = sorted(
        pool_blind_scores.values(),
        key=lambda r: (-r["score"], -r["s_teacher"], -r["s_base_low"], r["sample_id"]),
    )
    proposed_selected_sids = [r["sample_id"] for r in ranked_pool[:BUDGET_K]]

    locked_payload = {
        "protocol_version": "day16-trackA-v1",
        "pool_size": len(active_pool),
        "k": BUDGET_K,
        "baseline_seed": BASELINE_SEED,
        "baseline_selected": baseline_selected_sids,
        "proposed_selected": proposed_selected_sids,
    }
    locked_bytes = json.dumps(locked_payload, indent=2, sort_keys=True).encode("utf-8")
    locked_hash = hashlib.sha256(locked_bytes).hexdigest()
    locked_payload["lock_sha256"] = locked_hash

    locked_path = out_dir / "results" / "pool_rankings_locked.json"
    with open(locked_path, "w", encoding="utf-8") as f:
        json.dump(locked_payload, f, indent=2)
    print(f"[Phase 1] LOCKED top-{BUDGET_K} selections -> {locked_path} (sha256={locked_hash[:12]}...)")

    # =========================================================================
    # PHASE 2: POST-LOCK GROUND-TRUTH VERIFICATION (UNLOCK GT NOW)
    # =========================================================================
    gt_noncrowd, gt_crowd = load_person_ground_truth(Path(args.ann_zip))

    pool_eval = {}
    for cid, sid, path in active_pool:
        rec = pool_blind_scores[sid]
        base_boxes = [d["box"] for d in rec["base_det"]]
        gts = gt_noncrowd[cid]
        crowds = gt_crowd[cid]

        small_gts = [g for g in gts if (g[3] - g[1]) < SMALL_GT_HEIGHT_PX]
        missed_small_gts = []
        matched_small_gts = []
        for g in small_gts:
            max_iou = max((box_iou(g, pb) for pb in base_boxes), default=0.0)
            entry = {"box": g, "height_px": round(g[3] - g[1], 2), "max_iou_base": round(max_iou, 4)}
            if max_iou < IOU_MATCH_THR:
                missed_small_gts.append(entry)
            else:
                matched_small_gts.append(entry)

        # Diagnostic info for error analysis (e.g., near-boundary missed 32..48px, crowd regions)
        near_boundary_missed = [
            {
                "box": g,
                "height_px": round(g[3] - g[1], 2),
                "max_iou_base": round(max((box_iou(g, pb) for pb in base_boxes), default=0.0), 4),
            }
            for g in gts
            if SMALL_GT_HEIGHT_PX <= (g[3] - g[1]) < 48.0
            and max((box_iou(g, pb) for pb in base_boxes), default=0.0) < IOU_MATCH_THR
        ]

        verified = len(missed_small_gts) > 0
        pool_eval[sid] = {
            **rec,
            "n_gt_person_noncrowd": len(gts),
            "n_gt_person_crowd": len(crowds),
            "gt_small_missed": missed_small_gts,
            "gt_small_matched": matched_small_gts,
            "gt_near_boundary_missed_32_48": near_boundary_missed,
            "gt_crowd_boxes": crowds,
            "verified": verified,
        }

    # Evaluate locked selections
    base_hits = sum(1 for sid in baseline_selected_sids if pool_eval[sid]["verified"])
    prop_hits = sum(1 for sid in proposed_selected_sids if pool_eval[sid]["verified"])
    pool_total_pos = sum(1 for sid in pool_sids if pool_eval[sid]["verified"])
    overlap_sids = sorted(set(baseline_selected_sids) & set(proposed_selected_sids))

    base_rate = base_hits / BUDGET_K
    prop_rate = prop_hits / BUDGET_K
    diff_pp = (prop_rate - base_rate) * 100.0
    ratio = (prop_rate / base_rate) if base_hits > 0 else None

    _, fisher_p_two = fisher_exact(
        [[prop_hits, BUDGET_K - prop_hits], [base_hits, BUDGET_K - base_hits]],
        alternative="two-sided",
    )
    _, fisher_p_greater = fisher_exact(
        [[prop_hits, BUDGET_K - prop_hits], [base_hits, BUDGET_K - base_hits]],
        alternative="greater",
    )

    # Monte Carlo expectation of random baseline (10,000 draws, diagnostic only)
    mc_rng = random.Random(2026)
    mc_hits = [sum(1 for s in mc_rng.sample(pool_sids, BUDGET_K) if pool_eval[s]["verified"]) for _ in range(10000)]
    mc_mean = sum(mc_hits) / len(mc_hits)
    mc_ge_prop = sum(1 for h in mc_hits if h >= prop_hits) / len(mc_hits)

    # Full-pool Average Precision of proposed ranking (secondary diagnostic)
    hits_so_far, ap_sum = 0, 0.0
    for idx, r in enumerate(ranked_pool, 1):
        if pool_eval[r["sample_id"]]["verified"]:
            hits_so_far += 1
            ap_sum += hits_so_far / idx
    pool_ap = ap_sum / max(1, pool_total_pos)

    print("\n================ PHASE 2 VERIFIED RESULTS ================")
    print(f"Pool total positives (missed person h<32px): {pool_total_pos}/{len(pool_sids)} ({100*pool_total_pos/len(pool_sids):.2f}%)")
    print(f"Baseline (random, seed={BASELINE_SEED}): {base_hits}/{BUDGET_K} ({100*base_rate:.1f}%)")
    print(f"Proposed (disagreement)     : {prop_hits}/{BUDGET_K} ({100*prop_rate:.1f}%)")
    print(f"Absolute lift               : {diff_pp:+.1f} percentage points")
    if ratio is not None:
        print(f"Relative lift               : {ratio:.2f}x")
    print(f"Fisher exact p (two-sided)  : {fisher_p_two:.6f} (one-sided: {fisher_p_greater:.6f})")
    print(f"Monte Carlo random mean     : {mc_mean:.2f}/{BUDGET_K} ({100*mc_mean/BUDGET_K:.2f}%), P(rand >= prop) = {mc_ge_prop:.6f}")
    print(f"Full-pool ranking AP        : {pool_ap:.4f}")
    print(f"Overlap between lists       : {len(overlap_sids)} ({overlap_sids})")

    print("\n--- PROPOSED TOP 20 ---")
    for rank, sid in enumerate(proposed_selected_sids, 1):
        e = pool_eval[sid]
        print(
            f"  #{rank:02d} {sid} verified={str(e['verified']):5s} score={e['score']:.4f} "
            f"(tm={e['s_teacher']:.3f}, low={e['s_base_low']:.3f}) "
            f"missed32={len(e['gt_small_missed'])} near32_48={len(e['gt_near_boundary_missed_32_48'])} "
            f"crowd={e['n_gt_person_crowd']}"
        )

    print("\n--- BASELINE TOP 20 (seed=16) ---")
    for rank, sid in enumerate(baseline_selected_sids, 1):
        e = pool_eval[sid]
        print(
            f"  #{rank:02d} {sid} verified={str(e['verified']):5s} score={e['score']:.4f} "
            f"missed32={len(e['gt_small_missed'])}"
        )

    # Export data_manifest.csv (exact template header)
    manifest_fields = [
        "sample_id",
        "source_name",
        "source_url",
        "source_version",
        "source_item_id",
        "access_date",
        "license_ref",
        "rights_status",
        "approved_use",
        "rights_checked_on",
        "rights_checked_by",
        "share_allowed",
        "transformations",
        "checksum",
        "role",
        "group_id",
    ]
    manifest_rows.sort(key=lambda r: ({"pool": 0, "dev": 1, "excluded": 2}[r["role"]], r["sample_id"]))
    with open(out_dir / "data_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=manifest_fields)
        w.writeheader()
        w.writerows(manifest_rows)

    # Export evidence/selected.csv (exact template header)
    # References point to the contact-sheet grids (all 20 per method visually inspected)
    # and dedicated zoomed evidence images for highlighted TPs & FPs (updated by generate_visuals.py)
    selected_rows = []
    for rank, sid in enumerate(baseline_selected_sids, 1):
        selected_rows.append(
            {
                "method": "baseline",
                "rank": rank,
                "sample_id": sid,
                "verified": "true" if pool_eval[sid]["verified"] else "false",
                "reference": f"figures/grid_baseline_top20.png#rank-{rank:02d}",
            }
        )
    for rank, sid in enumerate(proposed_selected_sids, 1):
        selected_rows.append(
            {
                "method": "proposed",
                "rank": rank,
                "sample_id": sid,
                "verified": "true" if pool_eval[sid]["verified"] else "false",
                "reference": f"figures/grid_proposed_top20.png#rank-{rank:02d}",
            }
        )
    with open(out_dir / "evidence" / "selected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "rank", "sample_id", "verified", "reference"])
        w.writeheader()
        w.writerows(selected_rows)

    # Save full experiment summary JSON
    summary = {
        "protocol": {
            "pool": "coco2017-val-non-nd-pool-169",
            "dev": "coco2017-val-non-nd-dev-31",
            "excluded_nd_count": len(manifest_rows) - len(active_dev) - len(active_pool),
            "k": BUDGET_K,
            "baseline_seed": BASELINE_SEED,
            "base_model": "yolo26n.pt (imgsz=640, conf>=0.30, class=person)",
            "teacher_model": "yolo26m.pt (imgsz=640, conf>=0.10, class=person)",
            "target_failure": "COCO GT person (iscrowd=0, height < 32 px) with max IoU < 0.50 against base yolo26n detections (conf >= 0.30)",
            "proposed_formula": f"{W_TEACHER}*s_teacher(h<{SMALL_CAND_HEIGHT_PX}px) + {W_BASE_LOW}*s_base_low(0.05<=conf<0.30, h<{SMALL_CAND_HEIGHT_PX}px)",
            "phash_min_dist_all_200": min_phash_dist,
            "lock_sha256": locked_hash,
        },
        "metrics": {
            "pool_size": len(pool_sids),
            "pool_total_positives": pool_total_pos,
            "pool_prevalence_pct": round(100.0 * pool_total_pos / len(pool_sids), 2),
            "baseline_hits": base_hits,
            "baseline_rate_pct": round(100.0 * base_rate, 2),
            "baseline_wilson_95": [round(100.0 * x, 2) for x in wilson_ci(base_hits, BUDGET_K)],
            "proposed_hits": prop_hits,
            "proposed_rate_pct": round(100.0 * prop_rate, 2),
            "proposed_wilson_95": [round(100.0 * x, 2) for x in wilson_ci(prop_hits, BUDGET_K)],
            "lift_pp": round(diff_pp, 2),
            "lift_ratio": round(ratio, 3) if ratio is not None else None,
            "fisher_exact_p_two_sided": round(float(fisher_p_two), 6),
            "fisher_exact_p_greater": round(float(fisher_p_greater), 6),
            "mc_random_mean_hits": round(mc_mean, 3),
            "mc_p_ge_proposed": round(mc_ge_prop, 6),
            "full_pool_ap": round(pool_ap, 4),
            "overlap_count": len(overlap_sids),
            "overlap_sample_ids": overlap_sids,
        },
        "baseline_details": [pool_eval[sid] for sid in baseline_selected_sids],
        "proposed_details": [pool_eval[sid] for sid in proposed_selected_sids],
    }
    with open(out_dir / "results" / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved manifest, evidence/selected.csv, and results/experiment_summary.json to {out_dir}")


if __name__ == "__main__":
    main()
