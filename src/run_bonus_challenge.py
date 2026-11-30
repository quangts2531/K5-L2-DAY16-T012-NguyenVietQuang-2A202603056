"""
Day 16 · Track A · Bonus Challenge (+15 pts):
  1. Additional label-free mining methods on the exact same pool (n=169, K=20):
       - Single-model multi-scale self-disagreement (yolo26n@1280 vs yolo26n@640)
       - SAHI 2x2 tiling raw vs tile-edge-filtered (Akyon et al., ICIP 2022)
       - Cross-generation teacher disagreement (yolo11s@640 vs yolo26n@640)
  2. Component ablation study:
       - Base near-threshold only (s_base_low)
       - Teacher disagreement only (s_teacher)
       - Proposed fusion (0.70*s_teacher + 0.30*s_base_low)
       - Size-prior ablation on teacher disagreement: h<32, h<36, h<48, and no height filter (all h)
  3. Multi-seed & multi-budget robustness study:
       - 30 explicit random seeds (seed=1..30) + 10,000 Monte Carlo random runs across K in {10, 15, 20, 25}
       - 2,000 pool bootstrap resamples for 95% CI of lift (Proposed - Random)

STRICT NO-LEAKAGE GUARANTEE:
  This script is a POST-HOC diagnostic & comparative benchmark only.
  It NEVER alters the locked primary submission (submission.json, evidence/selected.csv).
"""

import argparse
import collections
import json
import math
import random
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO


NON_ND_LICENSE_IDS = {1, 2, 4, 5, 7, 8}
BASE_CONF_THR = 0.30
IOU_MATCH_THR = 0.50
SMALL_GT_HEIGHT_PX = 32.0


def box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-9)


def run_person_detector(model: YOLO, img_path: Path, conf: float, imgsz: int = 640, device=0):
    res = model.predict(
        str(img_path), conf=conf, imgsz=imgsz, classes=[0], verbose=False, device=device
    )[0]
    dets = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for b, c in zip(xyxy, confs):
            dets.append((b.tolist(), float(c)))
    return dets


def run_sahi_tiled(model: YOLO, img_path: Path, conf=0.10, imgsz=640, grid=2, overlap=0.25, filter_cut=False, device=0):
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
            res = model.predict(crop, conf=conf, imgsz=imgsz, classes=[0], verbose=False, device=device)[0]
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, c in zip(xyxy, confs):
                    if filter_cut:
                        margin = 3.0
                        cut_l = x0 > 0 and b[0] <= margin
                        cut_t = y0 > 0 and b[1] <= margin
                        cut_r = x1 < W and b[2] >= (x1 - x0) - margin
                        cut_b = y1 < H and b[3] >= (y1 - y0) - margin
                        if cut_l or cut_t or cut_r or cut_b:
                            continue
                    all_boxes.append(([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], float(c)))

    all_boxes.sort(key=lambda t: t[1], reverse=True)
    kept = []
    for b, c in all_boxes:
        if all(box_iou(b, kb) < 0.50 for kb, _ in kept):
            kept.append((b, c))
    return kept


def max_unmatched_score(cands, base_boxes, h_max=36.0):
    vals = []
    for b, c in cands:
        h = b[3] - b[1]
        if (h_max is None or h < h_max) and all(box_iou(b, pb) < IOU_MATCH_THR for pb in base_boxes):
            vals.append(c)
    return max(vals) if vals else 0.0


def eval_ranking(rows, score_key):
    ranked = sorted(rows, key=lambda r: (-r[score_key], r["sample_id"]))
    n_pos = sum(1 for r in ranked if r["verified"])
    metrics = {}
    for k in (10, 15, 20, 25):
        hits = sum(1 for r in ranked[:k] if r["verified"])
        metrics[f"hits_at_{k}"] = hits
        metrics[f"prec_at_{k}"] = round(100.0 * hits / k, 2)
        metrics[f"rec_at_{k}"] = round(100.0 * hits / max(1, n_pos), 2)
    hits_so_far, ap_sum = 0, 0.0
    for idx, r in enumerate(ranked, 1):
        if r["verified"]:
            hits_so_far += 1
            ap_sum += hits_so_far / idx
    metrics["ap"] = round(ap_sum / max(1, n_pos), 4)
    metrics["nonzero"] = sum(1 for r in rows if r[score_key] > 0.0)
    return metrics


def render_bonus_figure(method_results, size_ablation, multiseed_30, mc_by_k, out_path: Path):
    fig = plt.figure(figsize=(16.5, 10.0), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Day 16 · Track A · Bonus Challenge: Multi-Method Benchmark, Component Ablation & Multi-Seed Robustness (Pool n=169)",
        fontsize=13.5, fontweight="bold", color="#14365d", y=0.975,
    )
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.26, left=0.18, right=0.97, top=0.90, bottom=0.08)

    # Panel A: Multi-Method & Component Ablation at K=20 (Precision@20 & AP)
    ax1 = fig.add_subplot(gs[0, 0])
    order = [
        ("baseline_seed16", "Random Baseline (seed=16)"),
        ("mc_random_mean", "Random Mean (30 seeds)"),
        ("s_mtile_raw", "SAHI 2x2 Raw (yolo26m)"),
        ("s_mtile_clean", "SAHI 2x2 Edge-Filtered"),
        ("s_n1280", "Multi-Scale (yolo26n@1280)"),
        ("s_y11s", "Cross-Gen (yolo11s@640)"),
        ("s_base_low", "Base Low-Conf Only"),
        ("s_teacher", "Teacher Only (yolo26m)"),
        ("s_proposed", "Proposed Fusion (0.7·tm+0.3·low)"),
    ]
    labels = [lbl for _, lbl in order]
    p20_vals = [method_results[k]["prec_at_20"] for k, _ in order]
    colors = ["#94a3b8", "#cbd5e1", "#f97316", "#fb923c", "#3b82f6", "#6366f1", "#0ea5e9", "#14b8a6", "#1f7a5a"]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, p20_vals, color=colors, edgecolor="#1e293b", linewidth=0.7, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("Precision@20 (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(A) Multi-Method Comparison & Component Ablation (K=20)", fontsize=10.5, fontweight="bold", color="#0f172a")
    for bar, (k, _) in zip(bars, order):
        v = method_results[k]["prec_at_20"]
        ap = method_results[k].get("ap")
        ap_str = f" (AP={ap:.2f})" if ap is not None else ""
        ax1.text(v + 1.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%{ap_str}", va="center", fontsize=8.3, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Size-Prior Ablation (h_max sensitivity)
    ax2 = fig.add_subplot(gs[0, 1])
    sz_order = [
        ("h_all", "No size filter\n(all heights)"),
        ("h_48", "h < 48 px"),
        ("h_36", "h < 36 px\n(Locked dev prior)"),
        ("h_32", "h < 32 px\n(Exact GT cutoff)"),
    ]
    x = np.arange(len(sz_order))
    w = 0.35
    p20_sz = [size_ablation[k]["prec_at_20"] for k, _ in sz_order]
    ap_sz = [100.0 * size_ablation[k]["ap"] for k, _ in sz_order]
    b1 = ax2.bar(x - w / 2, p20_sz, width=w, color="#1f7a5a", edgecolor="#1e293b", label="Precision@20 (%)")
    b2 = ax2.bar(x + w / 2, ap_sz, width=w, color="#2563eb", edgecolor="#1e293b", label="Full-Pool AP (×100)")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in sz_order], fontsize=8.8)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Score (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(B) Component Ablation: Impact of Small-Object Size Filter", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Multi-Seed Distribution (30 Explicit Seeds vs Proposed)
    ax3 = fig.add_subplot(gs[1, 0])
    hits_30 = [d["hits"] for d in multiseed_30]
    bins = np.arange(-0.5, 16.5, 1.0)
    ax3.hist(hits_30, bins=bins, color="#94a3b8", edgecolor="#1e293b", alpha=0.85, label="30 Random Baseline Seeds (seed=1..30)")
    ax3.axvline(np.mean(hits_30), color="#475569", linestyle="--", linewidth=2, label=f"30-Seed Mean: {np.mean(hits_30):.2f}/20")
    ax3.axvline(1, color="#dc2626", linestyle=":", linewidth=2, label="Locked Official Baseline (seed=16): 1/20")
    ax3.axvline(method_results["s_proposed"]["hits_at_20"], color="#1f7a5a", linewidth=2.8, label=f"Proposed Fusion: {method_results['s_proposed']['hits_at_20']}/20")
    ax3.set_xlim(-0.5, 16)
    ax3.set_xlabel("Verified Target-Failure Images Found in Top K=20", fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("Number of Seeds (out of 30)", fontsize=9.5, fontweight="bold")
    ax3.set_title("(C) Multi-Seed Robustness: 30 Independent Random Seeds vs Proposed", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax3.legend(fontsize=8.2, loc="upper center", frameon=True)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Panel D: Multi-Budget Sensitivity (K = 10, 15, 20, 25)
    ax4 = fig.add_subplot(gs[1, 1])
    ks = [10, 15, 20, 25]
    for key, name, col, mk in [
        ("s_proposed", "Proposed Fusion", "#1f7a5a", "o"),
        ("s_teacher", "Teacher Only (yolo26m)", "#14b8a6", "^"),
        ("s_base_low", "Base Low-Conf Only", "#0ea5e9", "s"),
        ("s_y11s", "Cross-Gen (yolo11s)", "#6366f1", "D"),
        ("s_n1280", "Multi-Scale (yolo26n@1280)", "#3b82f6", "v"),
    ]:
        ys = [method_results[key][f"prec_at_{k}"] for k in ks]
        ax4.plot(ks, ys, marker=mk, linewidth=2.0, color=col, label=name)
    mc_ys = [mc_by_k[str(k)]["mean_pct"] for k in ks]
    mc_std = [mc_by_k[str(k)]["std_pct"] for k in ks]
    ax4.plot(ks, mc_ys, linestyle="--", marker="x", linewidth=1.8, color="#64748b", label="Random Mean ± 1σ (10k runs)")
    ax4.fill_between(ks, [m - s for m, s in zip(mc_ys, mc_std)], [m + s for m, s in zip(mc_ys, mc_std)], color="#94a3b8", alpha=0.22)
    ax4.set_xticks(ks)
    ax4.set_ylim(0, 102)
    ax4.set_xlabel("Labeling Budget K (images)", fontsize=9.5, fontweight="bold")
    ax4.set_ylabel("Precision@K (%)", fontsize=9.5, fontweight="bold")
    ax4.set_title("(D) Multi-Budget Stability Across K ∈ {10, 15, 20, 25}", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax4.legend(fontsize=8.0, loc="center right", bbox_to_anchor=(0.99, 0.38), ncol=1, frameon=True)
    ax4.grid(True, linestyle="--", alpha=0.35)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ann-zip",
        default=r"d:\VisualCode\K5-L23-DAY10-NHOM012-Release\data_source\cache\annotations_trainval2017.zip",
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
        "--yolo11s-path",
        default=r"d:\VisualCode\K5-L23-Day07-Guideline-Taxonomy-QC\work\ai-review\yolo11s.pt",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent),
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure directly from saved bonus_challenge.json")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.plot_only:
        payload = json.loads((out_dir / "results" / "bonus_challenge.json").read_text(encoding="utf-8"))
        render_bonus_figure(
            payload["methods_and_ablation"],
            payload["size_prior_ablation"],
            payload["multiseed_30_baseline"],
            payload["monte_carlo_by_k"],
            out_dir / "figures" / "bonus_ablation_multiseed.png",
        )
        print("Re-rendered figures/bonus_ablation_multiseed.png from JSON.")
        return

    device = 0 if args.device == "0" else args.device

    with zipfile.ZipFile(args.ann_zip) as zf:
        coco = json.loads(zf.read("annotations/instances_val2017.json"))

    img_map = {im["id"]: im for im in coco["images"]}
    gt_noncrowd = collections.defaultdict(list)
    for a in coco["annotations"]:
        if a["category_id"] == 1 and a["iscrowd"] == 0:
            x, y, w, h = a["bbox"]
            gt_noncrowd[a["image_id"]].append([x, y, x + w, y + h])

    pool_items = []
    for p in sorted(Path(args.pool_dir).glob("*.jpg")):
        cid = int(p.stem)
        if img_map[cid]["license"] in NON_ND_LICENSE_IDS:
            pool_items.append((cid, f"coco-{cid:012d}", p))

    w_n = Path(args.model_dir) / "yolo26n.pt"
    w_m = Path(args.model_dir) / "yolo26m.pt"
    m_n = YOLO(str(w_n) if w_n.exists() else "yolo26n.pt")
    m_m = YOLO(str(w_m) if w_m.exists() else "yolo26m.pt")
    has_y11s = Path(args.yolo11s_path).exists()
    m_11s = YOLO(args.yolo11s_path) if has_y11s else None

    rows = []
    for cid, sid, path in pool_items:
        base_all = run_person_detector(m_n, path, conf=0.05, imgsz=640, device=device)
        base_det = [b for b, c in base_all if c >= BASE_CONF_THR]
        base_low = [(b, c) for b, c in base_all if c < BASE_CONF_THR]

        m_640 = run_person_detector(m_m, path, conf=0.10, imgsz=640, device=device)
        n_1280 = run_person_detector(m_n, path, conf=0.10, imgsz=1280, device=device)
        mtile_raw = run_sahi_tiled(m_m, path, conf=0.10, imgsz=640, grid=2, overlap=0.25, filter_cut=False, device=device)
        mtile_clean = run_sahi_tiled(m_m, path, conf=0.10, imgsz=640, grid=2, overlap=0.25, filter_cut=True, device=device)
        y11s_640 = run_person_detector(m_11s, path, conf=0.10, imgsz=640, device=device) if m_11s else []

        gts_small = [g for g in gt_noncrowd[cid] if (g[3] - g[1]) < SMALL_GT_HEIGHT_PX]
        verified = any(all(box_iou(g, pb) < IOU_MATCH_THR for pb in base_det) for g in gts_small)

        s_low = max_unmatched_score(base_low, base_det, 36.0)
        s_tm = max_unmatched_score(m_640, base_det, 36.0)
        s_y11s = max_unmatched_score(y11s_640, base_det, 36.0)
        s_prop = 0.70 * s_tm + 0.30 * s_low

        rows.append(
            {
                "sample_id": sid,
                "verified": verified,
                "s_base_low": s_low,
                "s_teacher": s_tm,
                "s_proposed": s_prop,
                "s_n1280": max_unmatched_score(n_1280, base_det, 36.0),
                "s_mtile_raw": max_unmatched_score(mtile_raw, base_det, 36.0),
                "s_mtile_clean": max_unmatched_score(mtile_clean, base_det, 36.0),
                "s_y11s": s_y11s,
                "s_cross_gen_ens": 0.45 * s_tm + 0.35 * s_y11s + 0.20 * s_low,
                # Size-prior ablations (using same fusion weights 0.70*teacher + 0.30*base_low)
                "sz_h32": 0.70 * max_unmatched_score(m_640, base_det, 32.0) + 0.30 * max_unmatched_score(base_low, base_det, 32.0),
                "sz_h36": s_prop,
                "sz_h48": 0.70 * max_unmatched_score(m_640, base_det, 48.0) + 0.30 * max_unmatched_score(base_low, base_det, 48.0),
                "sz_all": 0.70 * max_unmatched_score(m_640, base_det, None) + 0.30 * max_unmatched_score(base_low, base_det, None),
            }
        )

    # 1. Method & component ablation table
    method_keys = [
        "s_base_low",
        "s_teacher",
        "s_proposed",
        "s_n1280",
        "s_mtile_raw",
        "s_mtile_clean",
        "s_y11s",
        "s_cross_gen_ens",
    ]
    method_results = {k: eval_ranking(rows, k) for k in method_keys}

    # Add official seed=16 baseline + 30-seed random summary
    sids_sorted = [r["sample_id"] for r in rows]
    ver_map = {r["sample_id"]: r["verified"] for r in rows}

    multiseed_30 = []
    for sd in range(1, 31):
        picked = random.Random(sd).sample(sids_sorted, 20)
        hits = sum(1 for s in picked if ver_map[s])
        multiseed_30.append({"seed": sd, "hits": hits, "rate_pct": round(100.0 * hits / 20.0, 2)})

    s16_hits = next(d["hits"] for d in multiseed_30 if d["seed"] == 16)
    method_results["baseline_seed16"] = {
        "hits_at_20": s16_hits,
        "prec_at_20": round(100.0 * s16_hits / 20.0, 2),
        "ap": None,
    }
    mean30_hits = float(np.mean([d["hits"] for d in multiseed_30]))
    std30_hits = float(np.std([d["hits"] for d in multiseed_30], ddof=1))
    method_results["mc_random_mean"] = {
        "hits_at_20": round(mean30_hits, 2),
        "prec_at_20": round(100.0 * mean30_hits / 20.0, 2),
        "std_hits_30seeds": round(std30_hits, 2),
        "min_hits_30seeds": min(d["hits"] for d in multiseed_30),
        "max_hits_30seeds": max(d["hits"] for d in multiseed_30),
        "ap": None,
    }

    # 2. Size-prior ablation
    size_ablation = {
        "h_32": eval_ranking(rows, "sz_h32"),
        "h_36": eval_ranking(rows, "sz_h36"),
        "h_48": eval_ranking(rows, "sz_h48"),
        "h_all": eval_ranking(rows, "sz_all"),
    }

    # 3. Multi-budget Monte Carlo (10,000 draws for K in 10, 15, 20, 25)
    mc_by_k = {}
    rng_mc = random.Random(2026)
    for k in (10, 15, 20, 25):
        draws = [sum(1 for s in rng_mc.sample(sids_sorted, k) if ver_map[s]) for _ in range(10000)]
        pcts = [100.0 * d / k for d in draws]
        mc_by_k[str(k)] = {
            "mean_hits": round(float(np.mean(draws)), 3),
            "std_hits": round(float(np.std(draws)), 3),
            "mean_pct": round(float(np.mean(pcts)), 2),
            "std_pct": round(float(np.std(pcts)), 2),
            "p95_pct": round(float(np.percentile(pcts, 95)), 2),
        }

    # 4. Pool bootstrap (2,000 resamples) for 95% CI of Proposed P@20, Lift over prevalence, and AP
    rng_bs = np.random.default_rng(2026)
    n_pool = len(rows)
    bs_p20, bs_lift, bs_ap = [], [], []
    for _ in range(2000):
        idx = rng_bs.integers(0, n_pool, size=n_pool)
        sample_rows = [rows[i] for i in idx]
        n_pos = sum(1 for r in sample_rows if r["verified"])
        if n_pos == 0:
            continue
        ranked = sorted(sample_rows, key=lambda r: (-r["s_proposed"], r["sample_id"]))
        p20 = 100.0 * sum(1 for r in ranked[:20] if r["verified"]) / 20.0
        prev = 100.0 * n_pos / n_pool
        bs_p20.append(p20)
        bs_lift.append(p20 - prev)
        h_cum, ap_s = 0, 0.0
        for rank_i, r in enumerate(ranked, 1):
            if r["verified"]:
                h_cum += 1
                ap_s += h_cum / rank_i
        bs_ap.append(ap_s / n_pos)

    bootstrap_ci = {
        "n_resamples": 2000,
        "proposed_p20_ci95": [round(float(np.percentile(bs_p20, 2.5)), 2), round(float(np.percentile(bs_p20, 97.5)), 2)],
        "lift_over_prev_pp_ci95": [round(float(np.percentile(bs_lift, 2.5)), 2), round(float(np.percentile(bs_lift, 97.5)), 2)],
        "ap_ci95": [round(float(np.percentile(bs_ap, 2.5)), 4), round(float(np.percentile(bs_ap, 97.5)), 4)],
    }

    # Print clean summary
    print("=== BONUS CHALLENGE: MULTI-METHOD & ABLATION (POOL n=169) ===")
    for k in ["baseline_seed16", "mc_random_mean"] + method_keys:
        m = method_results[k]
        print(
            f"  {k:18s} | P@10={str(m.get('prec_at_10', '-')):>5s} | P@15={str(m.get('prec_at_15', '-')):>5s} "
            f"| P@20={m['prec_at_20']:5.1f}% ({m['hits_at_20']}/20) | P@25={str(m.get('prec_at_25', '-')):>5s} "
            f"| AP={str(m.get('ap', '-')):>6s}"
        )
    print("\n=== SIZE-PRIOR ABLATION (h_max) ===")
    for k, m in size_ablation.items():
        print(f"  {k:8s} | P@20={m['prec_at_20']:5.1f}% ({m['hits_at_20']}/20) | AP={m['ap']:.4f}")
    print("\n=== 30-SEED RANDOM BASELINE (seed=1..30) ===")
    print(f"  mean={mean30_hits:.2f}/20 ({100*mean30_hits/20:.1f}%), std={std30_hits:.2f}, min={method_results['mc_random_mean']['min_hits_30seeds']}, max={method_results['mc_random_mean']['max_hits_30seeds']}")
    print("  Bootstrap 95% CI:", bootstrap_ci)

    out_json = out_dir / "results" / "bonus_challenge.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "note": "Post-hoc diagnostic bonus study (Slide 54). Does not alter the locked primary submission.",
        "methods_and_ablation": method_results,
        "size_prior_ablation": size_ablation,
        "multiseed_30_baseline": multiseed_30,
        "monte_carlo_by_k": mc_by_k,
        "bootstrap_ci": bootstrap_ci,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    render_bonus_figure(
        method_results, size_ablation, multiseed_30, mc_by_k, out_dir / "figures" / "bonus_ablation_multiseed.png"
    )
    print(f"\nSaved {out_json} and figures/bonus_ablation_multiseed.png")


if __name__ == "__main__":
    main()
