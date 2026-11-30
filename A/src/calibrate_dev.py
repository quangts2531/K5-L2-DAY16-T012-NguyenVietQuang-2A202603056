"""
Dev-set ONLY calibration & ablation for Day 16 Track A: Small-Person Missed-Detection Mining.

Strict no-leakage rule:
  This script ONLY inspects the dev split (coco250_calib, non-ND Creative Commons licenses, n=31).
  It NEVER accesses the candidate pool split (coco250) or pool ground-truth labels.
"""

import argparse
import collections
import json
import zipfile
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


NON_ND_LICENSE_IDS = {1, 2, 4, 5, 7, 8}  # Exclude 3 (CC BY-NC-ND) and 6 (CC BY-ND)


def box_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-9)


def run_full(model, img_path, conf=0.05, imgsz=640, device=0):
    res = model.predict(
        str(img_path), conf=conf, imgsz=imgsz, classes=[0], verbose=False, device=device
    )[0]
    out = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for b, c in zip(xyxy, confs):
            out.append((b.tolist(), float(c)))
    return out


def run_sahi_tiled(
    model, img_path, conf=0.10, imgsz=640, grid=2, overlap=0.25, filter_cut_edges=False, device=0
):
    """SAHI-inspired overlapping slice inference mapped back to full image coordinates."""
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    tw = int(round(W / (grid - overlap * (grid - 1))))
    th = int(round(H / (grid - overlap * (grid - 1))))
    sx = int(round(tw * (1.0 - overlap))) if grid > 1 else W
    sy = int(round(th * (1.0 - overlap))) if grid > 1 else H

    all_boxes = []
    for gx in range(grid):
        for gy in range(grid):
            x0 = min(gx * sx, max(0, W - tw))
            y0 = min(gy * sy, max(0, H - th))
            x1 = min(W, x0 + tw)
            y1 = min(H, y0 + th)
            crop = im.crop((x0, y0, x1, y1))
            res = model.predict(
                crop, conf=conf, imgsz=imgsz, classes=[0], verbose=False, device=device
            )[0]
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, c in zip(xyxy, confs):
                    if filter_cut_edges:
                        # Discard boxes touching an *internal* tile cut (truncation artifact)
                        margin = 3.0
                        cut_left = x0 > 0 and b[0] <= margin
                        cut_top = y0 > 0 and b[1] <= margin
                        cut_right = x1 < W and b[2] >= (x1 - x0) - margin
                        cut_bottom = y1 < H and b[3] >= (y1 - y0) - margin
                        if cut_left or cut_top or cut_right or cut_bottom:
                            continue
                    mapped = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                    all_boxes.append((mapped, float(c)))

    all_boxes.sort(key=lambda t: t[1], reverse=True)
    kept = []
    for b, c in all_boxes:
        if all(box_iou(b, kb) < 0.50 for kb, _ in kept):
            kept.append((b, c))
    return kept


def score_unmatched_small(cands, base_boxes, h_max=36.0, iou_thr=0.50):
    unmatched = []
    for b, c in cands:
        h = b[3] - b[1]
        if h < h_max and all(box_iou(b, pb) < iou_thr for pb in base_boxes):
            unmatched.append(c)
    return max(unmatched) if unmatched else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ann-zip",
        default=r"d:\VisualCode\K5-L23-DAY10-NHOM012-Release\data_source\cache\annotations_trainval2017.zip",
    )
    parser.add_argument(
        "--dev-dir",
        default=r"d:\VisualCode\K5-L23-DAY10-NHOM012-Release\data_source\coco250_calib\images\train2017",
    )
    parser.add_argument(
        "--model-dir",
        default=r"d:\VisualCode\K5-L2-DAY08-2A202603073-NguyenTruongGiang-AIPrelabel\models",
    )
    parser.add_argument(
        "--out-json",
        default=str(Path(__file__).resolve().parent.parent / "results" / "dev_calibration.json"),
    )
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    device = 0 if args.device == "0" else args.device

    with zipfile.ZipFile(args.ann_zip) as zf:
        coco = json.loads(zf.read("annotations/instances_val2017.json"))

    img_map = {im["id"]: im for im in coco["images"]}
    ann_by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        if a["category_id"] == 1 and a["iscrowd"] == 0:
            x, y, w, h = a["bbox"]
            ann_by_img[a["image_id"]].append([x, y, x + w, y + h])

    dev_files = []
    for p in sorted(Path(args.dev_dir).glob("*.jpg")):
        cid = int(p.stem)
        if img_map[cid]["license"] in NON_ND_LICENSE_IDS:
            dev_files.append((cid, p))

    base_w = Path(args.model_dir) / "yolo26n.pt"
    teacher_w = Path(args.model_dir) / "yolo26m.pt"
    base_model = YOLO(str(base_w) if base_w.exists() else "yolo26n.pt")
    teacher_model = YOLO(str(teacher_w) if teacher_w.exists() else "yolo26m.pt")

    records = []
    for cid, path in dev_files:
        gts = ann_by_img[cid]
        base_all = run_full(base_model, path, conf=0.05, imgsz=640, device=device)
        base_det = [b for b, c in base_all if c >= 0.30]
        base_low = [(b, c) for b, c in base_all if c < 0.30]

        n_1280 = run_full(base_model, path, conf=0.10, imgsz=1280, device=device)
        m_640 = run_full(teacher_model, path, conf=0.10, imgsz=640, device=device)
        m_1280 = run_full(teacher_model, path, conf=0.10, imgsz=1280, device=device)
        m_tile_raw = run_sahi_tiled(
            teacher_model, path, conf=0.10, imgsz=640, grid=2, overlap=0.25, filter_cut_edges=False, device=device
        )
        m_tile_clean = run_sahi_tiled(
            teacher_model, path, conf=0.10, imgsz=640, grid=2, overlap=0.25, filter_cut_edges=True, device=device
        )

        missed_h32 = [g for g in gts if (g[3] - g[1]) < 32.0 and all(box_iou(g, pb) < 0.50 for pb in base_det)]

        s_low = score_unmatched_small(base_low, base_det, 36.0)
        s_n1280 = score_unmatched_small(n_1280, base_det, 36.0)
        s_m640 = score_unmatched_small(m_640, base_det, 36.0)
        s_m1280 = score_unmatched_small(m_1280, base_det, 36.0)
        s_mtile_raw = score_unmatched_small(m_tile_raw, base_det, 36.0)
        s_mtile_clean = score_unmatched_small(m_tile_clean, base_det, 36.0)

        rec = {
            "coco_id": cid,
            "file": path.name,
            "missed_h32": len(missed_h32) > 0,
            "missed_h32_count": len(missed_h32),
            "s_low": s_low,
            "s_n1280": s_n1280,
            "s_m640": s_m640,
            "s_m1280": s_m1280,
            "s_mtile_raw": s_mtile_raw,
            "s_mtile_clean": s_mtile_clean,
            # Composite: Teacher high-res + Teacher 640 + Base near-threshold margin
            "s_fusion_m640_low": 0.70 * s_m640 + 0.30 * s_low,
            "s_fusion_m1280_low": 0.70 * s_m1280 + 0.30 * s_low,
            "s_fusion_all": 0.45 * s_m640 + 0.35 * s_m1280 + 0.20 * s_low,
        }
        records.append(rec)

    n = len(records)
    n_pos = sum(r["missed_h32"] for r in records)
    print(f"DEV (coco250_calib non-ND) n={n}, missed_h32={n_pos}/{n} ({100*n_pos/n:.1f}%)")

    methods = [
        "s_low",
        "s_n1280",
        "s_mtile_raw",
        "s_mtile_clean",
        "s_m640",
        "s_m1280",
        "s_fusion_m640_low",
        "s_fusion_m1280_low",
        "s_fusion_all",
    ]
    summary = {}
    for k in methods:
        ranked = sorted(records, key=lambda r: (r[k], -r["coco_id"]), reverse=True)
        h5 = sum(r["missed_h32"] for r in ranked[:5])
        h8 = sum(r["missed_h32"] for r in ranked[:8])
        hits, ap_sum = 0, 0.0
        for idx, r in enumerate(ranked, 1):
            if r["missed_h32"]:
                hits += 1
                ap_sum += hits / idx
        ap = ap_sum / max(1, hits)
        nz = sum(1 for r in records if r[k] > 0)
        summary[k] = {"p_at_5": h5, "p_at_8": h8, "ap": round(ap, 4), "nonzero": nz}
        print(f"  {k:20s} | P@5={h5}/5 | P@8={h8}/8 | AP={ap:.4f} | nonzero={nz}")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"n_dev": n, "n_pos": n_pos, "summary": summary, "records": records}, f, indent=2)
    print(f"Saved dev ablation to {out_path}")


if __name__ == "__main__":
    main()
