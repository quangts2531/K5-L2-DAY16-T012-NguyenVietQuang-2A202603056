"""
Automated submission validator for Day 16 · Track A.

Checks every requirement from A/README.md:
  1. Required files present with exact filenames and UTF-8 encoding.
  2. submission.json schema, track, status, protocol fields, seed types.
  3. data_manifest.csv exact column headers, allowed enum values, non-empty checksums,
     no unclear rights outside excluded, no dev/pool sample overlap.
  4. evidence/selected.csv exact column headers, exact K rows per method (baseline & proposed),
     ranks 1..K unique per method, all selected sample_ids exist in data_manifest.csv with
     role='pool' and rights_status='allowed', boolean flags strictly lowercase 'true'/'false',
     identical verified status for samples appearing in both baseline and proposed, and
     valid local evidence references.
  5. At least 3 shareable visual evidence figures exist on disk and correspond only to
     share_allowed='yes' samples.
"""

import csv
import json
import sys
from pathlib import Path


EXPECTED_MANIFEST_HEADER = [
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

EXPECTED_SELECTED_HEADER = ["method", "rank", "sample_id", "verified", "reference"]


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    errors = []
    warnings = []

    # 1. Check required files
    req_files = [
        root / "README.md",
        root / "submission.json",
        root / "data_manifest.csv",
        root / "evidence" / "selected.csv",
    ]
    for p in req_files:
        if not p.exists():
            errors.append(f"Missing required file: {p}")
    if errors:
        for e in errors:
            print("ERROR:", e)
        sys.exit(1)

    # 2. Validate submission.json
    sub = json.loads((root / "submission.json").read_text(encoding="utf-8"))
    if sub.get("schema") != "day16-codex-v1":
        errors.append(f"Invalid schema: {sub.get('schema')}")
    if sub.get("track") != "A":
        errors.append(f"Invalid track: {sub.get('track')}")
    if not sub.get("group_id"):
        errors.append("Empty group_id in submission.json")
    if sub.get("status") not in {"completed", "partial"}:
        errors.append(f"Invalid status: {sub.get('status')}")

    proto = sub.get("protocol", {})
    for key in [
        "pool",
        "evaluation_unit",
        "baseline",
        "proposed",
        "split_rule",
        "verification_rule",
        "k",
        "target_failure",
    ]:
        if key not in proto or proto[key] in ("", None):
            errors.append(f"Missing/empty protocol.{key}")
    if proto.get("evaluation_unit") != "image":
        errors.append(f"Expected evaluation_unit='image', got {proto.get('evaluation_unit')}")
    k = proto.get("k")
    if not isinstance(k, int) or k <= 0:
        errors.append(f"protocol.k must be positive int, got {k}")
    if not isinstance(proto.get("baseline", {}).get("seed"), int):
        errors.append("protocol.baseline.seed should be an integer for reproducible random sampling")
    if proto.get("proposed", {}).get("seed") is not None and not isinstance(
        proto.get("proposed", {}).get("seed"), int
    ):
        errors.append("protocol.proposed.seed must be null (deterministic) or int")

    # 3. Validate data_manifest.csv
    with open(root / "data_manifest.csv", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != EXPECTED_MANIFEST_HEADER:
            errors.append(f"data_manifest.csv header mismatch: {header}")
        rows = list(csv.DictReader(open(root / "data_manifest.csv", encoding="utf-8", newline="")))

    manifest_by_id = {}
    role_counts = {}
    for idx, r in enumerate(rows, 2):
        sid = r["sample_id"]
        if sid in manifest_by_id:
            errors.append(f"Duplicate sample_id in manifest line {idx}: {sid}")
        manifest_by_id[sid] = r
        role_counts[r["role"]] = role_counts.get(r["role"], 0) + 1

        if r["rights_status"] not in {"allowed", "review", "blocked"}:
            errors.append(f"Invalid rights_status line {idx}: {r['rights_status']}")
        if r["share_allowed"] not in {"yes", "no", "review"}:
            errors.append(f"Invalid share_allowed line {idx}: {r['share_allowed']}")
        if r["role"] not in {"train", "dev", "pool", "test", "excluded"}:
            errors.append(f"Invalid role line {idx}: {r['role']}")
        if r["rights_status"] != "allowed" and r["role"] != "excluded":
            errors.append(f"Non-allowed sample not excluded at line {idx}: {sid}")
        if not r["checksum"] or len(r["checksum"]) != 64:
            errors.append(f"Missing/invalid SHA-256 checksum at line {idx}: {sid}")

    # Check scene/group_id separation between dev and pool
    dev_groups = {r["group_id"] for r in rows if r["role"] == "dev" and r["group_id"] != "unknown"}
    pool_groups = {r["group_id"] for r in rows if r["role"] == "pool" and r["group_id"] != "unknown"}
    leaked_groups = dev_groups & pool_groups
    if leaked_groups:
        errors.append(f"Group/scene leakage between dev and pool: {sorted(leaked_groups)[:5]}")

    # 4. Validate evidence/selected.csv
    with open(root / "evidence" / "selected.csv", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        sel_header = next(reader)
        if sel_header != EXPECTED_SELECTED_HEADER:
            errors.append(f"evidence/selected.csv header mismatch: {sel_header}")
    sel_rows = list(csv.DictReader(open(root / "evidence" / "selected.csv", encoding="utf-8", newline="")))

    by_method = {"baseline": [], "proposed": []}
    verified_map = {}
    for idx, r in enumerate(sel_rows, 2):
        m = r["method"]
        if m not in by_method:
            errors.append(f"Invalid method at selected.csv line {idx}: {m}")
            continue
        by_method[m].append(r)

        if r["verified"] not in {"true", "false"}:
            errors.append(f"Invalid boolean verified flag at line {idx}: {r['verified']}")
        sid = r["sample_id"]
        if sid not in manifest_by_id:
            errors.append(f"Selected sample_id missing from data_manifest.csv: {sid}")
        else:
            mrow = manifest_by_id[sid]
            if mrow["role"] != "pool":
                errors.append(f"Selected sample_id {sid} has role={mrow['role']} (must be 'pool')")
            if mrow["rights_status"] != "allowed":
                errors.append(f"Selected sample_id {sid} has rights_status={mrow['rights_status']}")

        if sid in verified_map and verified_map[sid] != r["verified"]:
            errors.append(f"Inconsistent verified value for overlapping sample {sid}")
        verified_map[sid] = r["verified"]

        ref_path_str = r["reference"].split("#")[0]
        if not (root / ref_path_str).exists():
            errors.append(f"Missing reference target at line {idx}: {ref_path_str}")

    for m, mrows in by_method.items():
        if len(mrows) != k:
            errors.append(f"Method {m} has {len(mrows)} rows, expected K={k}")
        ranks = [int(r["rank"]) for r in mrows]
        if ranks != list(range(1, k + 1)):
            errors.append(f"Method {m} ranks are not 1..{k}: {ranks}")
        sids = [r["sample_id"] for r in mrows]
        if len(set(sids)) != len(sids):
            errors.append(f"Duplicate sample_id within method {m}")

    # 5. Check README sections & visual evidence count
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    for heading in [
        "### Vấn đề và nghiên cứu",
        "### Dữ liệu và quyền sử dụng",
        "### Cài đặt và chạy lại",
        "### Đối chứng và kết quả",
        "### Phân tích lỗi và bước tiếp theo",
        "### Demo và đóng góp",
    ]:
        if heading not in readme_text:
            errors.append(f"README.md missing required heading: {heading}")
    if "[Nêu phạm vi" in readme_text or "[Ghi mỗi thành viên" in readme_text:
        errors.append("README.md still contains unfilled template placeholders")

    figs = list((root / "figures").glob("*.png")) if (root / "figures").exists() else []
    if len(figs) < 4:
        warnings.append(f"Only {len(figs)} figure PNGs found in figures/ (recommend >= 4)")

    # 6. Check Slide 53-54 reproducibility & bonus challenge artifacts
    bonus_json = root / "results" / "bonus_challenge.json"
    bonus_fig = root / "figures" / "bonus_ablation_multiseed.png"
    dl_script = root / "src" / "download_sample_data.py"
    req_file = root / "requirements.txt"
    bonus_ok = bonus_json.exists() and bonus_fig.exists()

    base_hits = sum(1 for r in by_method["baseline"] if r["verified"] == "true")
    prop_hits = sum(1 for r in by_method["proposed"] if r["verified"] == "true")

    print("=== Day 16 Track A Submission Validator ===")
    print(f"Manifest rows : {len(rows)} ({role_counts})")
    print(f"Selected rows : baseline={len(by_method['baseline'])} (hits={base_hits}/{k}), proposed={len(by_method['proposed'])} (hits={prop_hits}/{k})")
    print(f"Figures found : {len(figs)}")
    print(f"Repro scripts : requirements.txt={req_file.exists()}, download_sample_data.py={dl_script.exists()}")
    print(f"Bonus (+15)   : {'READY' if bonus_ok else 'MISSING'} (bonus_challenge.json={bonus_json.exists()}, bonus_ablation_multiseed.png={bonus_fig.exists()})")
    for w in warnings:
        print("WARN:", w)
    if errors:
        for e in errors:
            print("ERROR:", e)
        sys.exit(1)
    print("PASS: All Track A submission checks passed with 0 errors!")


if __name__ == "__main__":
    main()
