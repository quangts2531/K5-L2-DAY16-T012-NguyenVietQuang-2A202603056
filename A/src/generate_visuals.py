"""
Generate shareable annotated visual evidence figures for Day 16 · Track A.

All images used are verified non-NoDerivs Creative Commons COCO val2017 images
(share_allowed=yes in data_manifest.csv) with full license & Flickr URL attribution.

Outputs:
  - figures/poc_comparison.png        : PoC result bar chart + Precision@k curve (Slide 52 style)
  - figures/grid_proposed_top20.png   : 4x5 visual audit contact sheet of Proposed Top-20
  - figures/grid_baseline_top20.png   : 4x5 visual audit contact sheet of Baseline Top-20
  - figures/case_tp_*.png             : Detailed zoom-inset views of verified True Positives
  - figures/case_fp_*.png             : Detailed zoom-inset views of False Positives (error analysis)
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image


def draw_boxes(ax, item, show_labels=False, lw=1.8, xlim=None, ylim=None):
    def in_view(box):
        if xlim is None or ylim is None:
            return True
        x0, x1 = min(xlim), max(xlim)
        y0, y1 = min(ylim), max(ylim)
        return not (box[2] < x0 or box[0] > x1 or box[3] < y0 or box[1] > y1)

    # Green: base yolo26n detections (>= 0.30)
    for d in item["base_det"]:
        x1, y1, x2, y2 = d["box"]
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=lw * 0.85, edgecolor="#22c55e", facecolor="none"
        )
        ax.add_patch(rect)
        if show_labels and in_view(d["box"]):
            ax.text(
                x1, max(4, y1 - 3), f"base {d['conf']:.2f}",
                color="white", fontsize=7.2, fontweight="bold", clip_on=True,
                bbox=dict(facecolor="#15803d", edgecolor="none", pad=1.2, alpha=0.88),
            )

    # Cyan dashed: teacher unmatched small person candidates (h < 36 px)
    for idx, d in enumerate(item["teacher_unmatched_small"][:5]):
        x1, y1, x2, y2 = d["box"]
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=lw, edgecolor="#06b6d4", facecolor="none", linestyle="--"
        )
        ax.add_patch(rect)
        if show_labels and in_view(d["box"]) and (idx < 2 or xlim is not None):
            ax.text(
                x1, min(item["height"] - 4, y2 + 9), f"tm {d['conf']:.2f} ({d['height_px']:.0f}px)",
                color="black", fontsize=7.2, fontweight="bold", clip_on=True,
                bbox=dict(facecolor="#67e8f9", edgecolor="none", pad=1.2, alpha=0.92),
            )

    # Amber dotted: base low-conf unmatched small person candidates (0.05..0.30)
    for d in item["base_low_unmatched_small"][:3]:
        x1, y1, x2, y2 = d["box"]
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=lw * 0.9, edgecolor="#f59e0b", facecolor="none", linestyle=":"
        )
        ax.add_patch(rect)

    # Red solid: GT missed small persons (h < 32 px, iscrowd=0)
    for idx, g in enumerate(item["gt_small_missed"]):
        x1, y1, x2, y2 = g["box"]
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=lw * 1.15, edgecolor="#ef4444", facecolor="none"
        )
        ax.add_patch(rect)
        if show_labels and in_view(g["box"]) and (idx < 3 or xlim is not None):
            ax.text(
                x1, max(4, y1 - 3), f"GT miss ({g['height_px']:.0f}px)",
                color="white", fontsize=7.2, fontweight="bold", clip_on=True,
                bbox=dict(facecolor="#dc2626", edgecolor="none", pad=1.2, alpha=0.92),
            )


def render_grid(items, title, pool_dir: Path, out_path: Path):
    fig, axes = plt.subplots(4, 5, figsize=(20, 14.5), dpi=140)
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle(title, fontsize=16, fontweight="bold", color="#0f172a", y=0.985)

    for idx, (ax, item) in enumerate(zip(axes.flat, items), 1):
        img_path = pool_dir / item["file"]
        im = Image.open(img_path).convert("RGB")
        ax.imshow(im)
        draw_boxes(ax, item, show_labels=False, lw=1.4)
        status = "VERIFIED: TRUE" if item["verified"] else "VERIFIED: FALSE"
        bg = "#166534" if item["verified"] else "#991b1b"
        ax.set_title(
            f"#{idx:02d} {item['sample_id']} | s={item['score']:.2f}\n{status} (miss={len(item['gt_small_missed'])})",
            fontsize=8.5, fontweight="bold", color="white", backgroundcolor=bg, pad=4,
        )
        ax.axis("off")

    # Legend bar at bottom
    legend_handles = [
        patches.Patch(edgecolor="#ef4444", facecolor="none", linewidth=2, label="GT Missed Small Person (h < 32 px, IoU < 0.50)"),
        patches.Patch(edgecolor="#22c55e", facecolor="none", linewidth=2, label="Base Detector yolo26n (conf >= 0.30)"),
        patches.Patch(edgecolor="#06b6d4", facecolor="none", linewidth=2, linestyle="--", label="Teacher Disagreement Candidate (yolo26m, h < 36 px)"),
        patches.Patch(edgecolor="#f59e0b", facecolor="none", linewidth=2, linestyle=":", label="Base Sub-threshold Candidate (0.05 <= conf < 0.30)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.008))
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def render_case_detail(item, rank: int, tag: str, lic_text: str, pool_dir: Path, out_path: Path):
    img_path = pool_dir / item["file"]
    im = Image.open(img_path).convert("RGB")
    W, H = im.size

    # Pick focal box for zoom panel (first missed GT if TP, else top teacher candidate)
    focus_box = None
    focus_label = ""
    if item["gt_small_missed"]:
        focus_box = item["gt_small_missed"][0]["box"]
        focus_label = f"Zoom: Missed GT small person (h={item['gt_small_missed'][0]['height_px']:.1f}px)"
    elif item["teacher_unmatched_small"]:
        focus_box = item["teacher_unmatched_small"][0]["box"]
        focus_label = (
            f"Zoom: Top teacher candidate (conf={item['teacher_unmatched_small'][0]['conf']:.2f}, "
            f"h={item['teacher_unmatched_small'][0]['height_px']:.1f}px)"
        )
    elif item["base_low_unmatched_small"]:
        focus_box = item["base_low_unmatched_small"][0]["box"]
        focus_label = f"Zoom: Base sub-threshold candidate (conf={item['base_low_unmatched_small'][0]['conf']:.2f})"

    fig = plt.figure(figsize=(14.5, 6.6), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    title_color = "#166534" if tag == "TRUE POSITIVE" else "#991b1b"
    fig.suptitle(
        f"[{tag}] Proposed Rank #{rank:02d} · {item['sample_id']} ({W}×{H}) · score={item['score']:.3f} "
        f"(teacher={item['s_teacher']:.3f}, base_low={item['s_base_low']:.3f})",
        fontsize=12.5, fontweight="bold", color=title_color, y=0.975,
    )
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.10, left=0.03, right=0.97, top=0.88, bottom=0.13)
    ax_full = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])

    ax_full.imshow(im)
    # Keep full view clean when crowded (>3 missed GT); zoom panel shows detailed labels
    full_labels = len(item["gt_small_missed"]) <= 3
    draw_boxes(ax_full, item, show_labels=full_labels, lw=1.9)
    ax_full.set_title(
        f"Full Image (GT missed <32px: {len(item['gt_small_missed'])}, Base dets: {len(item['base_det'])})",
        fontsize=10, fontweight="bold", color="#1e293b", pad=6,
    )
    ax_full.axis("off")

    if focus_box is not None:
        cx = 0.5 * (focus_box[0] + focus_box[2])
        cy = 0.5 * (focus_box[1] + focus_box[3])
        bw = max(focus_box[2] - focus_box[0], 24.0)
        bh = max(focus_box[3] - focus_box[1], 24.0)
        pad = max(bw, bh) * 3.0
        zx1 = max(0, int(cx - pad))
        zy1 = max(0, int(cy - pad))
        zx2 = min(W, int(cx + pad))
        zy2 = min(H, int(cy + pad))

        # Highlight zoom crop box on full image
        ax_full.add_patch(
            patches.Rectangle((zx1, zy1), zx2 - zx1, zy2 - zy1, linewidth=1.8, edgecolor="#eab308", facecolor="none")
        )

        ax_zoom.imshow(im)
        draw_boxes(ax_zoom, item, show_labels=True, lw=2.2, xlim=(zx1, zx2), ylim=(zy1, zy2))
        ax_zoom.set_xlim(zx1, zx2)
        ax_zoom.set_ylim(zy2, zy1)
        ax_zoom.set_title(focus_label, fontsize=10, fontweight="bold", color="#1e293b", pad=6)
    else:
        ax_zoom.text(0.5, 0.5, "No candidate box", ha="center", va="center")
    ax_zoom.axis("off")

    legend_handles = [
        patches.Patch(edgecolor="#ef4444", facecolor="none", linewidth=2, label="Red: GT missed person (<32px)"),
        patches.Patch(edgecolor="#22c55e", facecolor="none", linewidth=2, label="Green: Base yolo26n (>=0.30)"),
        patches.Patch(edgecolor="#06b6d4", facecolor="none", linewidth=2, linestyle="--", label="Cyan: Teacher yolo26m (<36px)"),
        patches.Patch(edgecolor="#f59e0b", facecolor="none", linewidth=2, linestyle=":", label="Amber: Base low-conf (<0.30)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 0.045))
    fig.text(
        0.5, 0.012,
        f"Source: COCO val2017 (id={item['coco_id']}) · License: {lic_text}",
        ha="center", fontsize=8.2, color="#475569",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_poc_chart(summary, out_path: Path):
    m = summary["metrics"]
    k = summary["protocol"]["k"]
    prop_list = summary["proposed_details"]
    base_list = summary["baseline_details"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Slide 52 style bar chart with Wilson 95% CI + MC expected random reference
    labels = [
        f"Baseline\nRandom (seed=16)\n({m['baseline_hits']}/{k})",
        f"Monte Carlo\nRandom Expected\n({m['mc_random_mean_hits']:.2f}/{k})",
        f"Proposed\nDisagreement Mining\n({m['proposed_hits']}/{k})",
    ]
    vals = [m["baseline_rate_pct"], 100.0 * m["mc_random_mean_hits"] / k, m["proposed_rate_pct"]]
    colors = ["#94a3b8", "#cbd5e1", "#1f7a5a"]

    bars = ax1.bar(labels, vals, color=colors, width=0.55, edgecolor="#1e293b", linewidth=0.9)
    # Wilson 95% CI error bars for locked baseline and proposed
    ci_low = [
        m["baseline_rate_pct"] - m["baseline_wilson_95"][0],
        0.0,
        m["proposed_rate_pct"] - m["proposed_wilson_95"][0],
    ]
    ci_high = [
        m["baseline_wilson_95"][1] - m["baseline_rate_pct"],
        0.0,
        m["proposed_wilson_95"][1] - m["proposed_rate_pct"],
    ]
    ax1.errorbar(
        [0, 2],
        [vals[0], vals[2]],
        yerr=[[ci_low[0], ci_low[2]], [ci_high[0], ci_high[2]]],
        fmt="none",
        ecolor="#0f172a",
        elinewidth=1.6,
        capsize=6,
    )
    for idx, (bar, v) in enumerate(zip(bars, vals)):
        y_off = (ci_high[idx] + 2.5) if idx in (0, 2) else 2.5
        ax1.text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#0f172a")

    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Target Failure Hit Rate @ K=20 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        f"Track A PoC Result (Pool n={m['pool_size']}, K={k})\nLift: +{m['lift_pp']:.1f} pp vs seed=16 | Fisher p = {m['fisher_exact_p_two_sided']:.5f}",
        fontsize=11, fontweight="bold", color="#14365d", pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Cumulative Precision@k curve (k=1..20)
    ks = np.arange(1, k + 1)
    prop_prec = [100.0 * sum(1 for x in prop_list[:i] if x["verified"]) / i for i in ks]
    base_prec = [100.0 * sum(1 for x in base_list[:i] if x["verified"]) / i for i in ks]
    pool_prev = m["pool_prevalence_pct"]

    ax2.plot(ks, prop_prec, marker="o", linewidth=2.4, color="#1f7a5a", label="Proposed (Teacher + Base Low-Conf)")
    ax2.plot(ks, base_prec, marker="s", linewidth=2.0, color="#64748b", linestyle="--", label="Baseline Random (seed=16)")
    ax2.axhline(pool_prev, color="#dc2626", linestyle=":", linewidth=1.6, label=f"Pool True Prevalence ({pool_prev:.1f}%)")
    ax2.fill_between(ks, base_prec, prop_prec, color="#1f7a5a", alpha=0.10)
    ax2.set_xlim(1, k)
    ax2.set_ylim(0, 105)
    ax2.set_xticks([1, 5, 10, 15, 20])
    ax2.set_xlabel("Top-k Ranked Images", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Precision@k (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Precision@k Trajectory Across Budget k = 1..20", fontsize=11, fontweight="bold", color="#14365d", pad=10)
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pool-dir",
        default=r"d:\VisualCode\K5-L23-DAY10-NHOM012-Release\data_source\coco250\images\train2017",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    pool_dir = Path(args.pool_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((out_dir / "results" / "experiment_summary.json").read_text(encoding="utf-8"))
    manifest = {
        r["sample_id"]: r
        for r in csv.DictReader(open(out_dir / "data_manifest.csv", encoding="utf-8", newline=""))
    }

    # 1. PoC comparison chart
    render_poc_chart(summary, fig_dir / "poc_comparison.png")

    # 2. Full top-20 visual contact sheets
    render_grid(
        summary["proposed_details"],
        f"Proposed Method Top-20 Selected Pool Images ({summary['metrics']['proposed_hits']}/20 Verified True · 70.0%)",
        pool_dir,
        fig_dir / "grid_proposed_top20.png",
    )
    render_grid(
        summary["baseline_details"],
        f"Baseline Random (seed=16) Top-20 Selected Pool Images ({summary['metrics']['baseline_hits']}/20 Verified True · 5.0%)",
        pool_dir,
        fig_dir / "grid_baseline_top20.png",
    )

    # 3. Dedicated high-res zoomed figures for top TPs and ALL 6 FPs (for thorough error analysis!)
    prop = summary["proposed_details"]
    dedicated_refs = {}

    # Top 4 representative True Positives (ranks 1, 3, 7, 11[overlap])
    tp_ranks = [1, 3, 7, 11]
    for r in tp_ranks:
        item = prop[r - 1]
        assert item["verified"], f"Rank {r} expected TP"
        fname = f"case_tp_rank{r:02d}_{item['sample_id']}.png"
        render_case_detail(item, r, "TRUE POSITIVE", manifest[item["sample_id"]]["license_ref"], pool_dir, fig_dir / fname)
        dedicated_refs[("proposed", r)] = f"figures/{fname}"

    # All 6 False Positives in Proposed Top-20 for complete visual root-cause audit
    for r, item in enumerate(prop, 1):
        if not item["verified"]:
            fname = f"case_fp_rank{r:02d}_{item['sample_id']}.png"
            render_case_detail(item, r, "FALSE POSITIVE", manifest[item["sample_id"]]["license_ref"], pool_dir, fig_dir / fname)
            dedicated_refs[("proposed", r)] = f"figures/{fname}"

    # Update evidence/selected.csv references to point to dedicated case figures where available
    sel_path = out_dir / "evidence" / "selected.csv"
    sel_rows = list(csv.DictReader(open(sel_path, encoding="utf-8", newline="")))
    for row in sel_rows:
        key = (row["method"], int(row["rank"]))
        if key in dedicated_refs:
            row["reference"] = dedicated_refs[key]
        elif row["method"] == "baseline" and row["sample_id"] == prop[10]["sample_id"]:
            # Overlap sample rank 7 in baseline also links to the same dedicated TP figure!
            row["reference"] = dedicated_refs[("proposed", 11)]

    with open(sel_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "rank", "sample_id", "verified", "reference"])
        w.writeheader()
        w.writerows(sel_rows)

    print(f"Generated {len(list(fig_dir.glob('*.png')))} visual evidence figures in {fig_dir}")


if __name__ == "__main__":
    main()
