#!/usr/bin/env python3
"""
scripts/generate_quality_report.py
==================================
Tự động quét toàn bộ dữ liệu đã xử lý và xuất báo cáo
chất lượng dữ liệu ra Markdown.

Chạy:
    python scripts/generate_quality_report.py
    # hoặc
    ./venv/bin/python scripts/generate_quality_report.py

Output:
    data/results/data_quality_report.md

Options:
    --project-root PATH    Thư mục gốc dự án (default: tự phát hiện)
    --output PATH          Đường dẫn file report (default: data/results/data_quality_report.md)
    --verbose              In chi tiết kết quả từng tiêu chí
"""

import argparse
import json
import os
import sys

# Thêm project root vào sys.path để import benchmark package
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.data_quality import DataQualityAssessor


def main():
    # emoji / Vietnamese in output must not crash when stdout is a pipe/file on Windows (cp1252)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="Sinh báo cáo chất lượng dữ liệu cho Zone-Aware-GNN"
    )
    parser.add_argument(
        "--project-root",
        default=PROJECT_ROOT,
        help="Thư mục gốc dự án (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Đường dẫn file report output "
             "(default: data/results/data_quality_report.md)",
    )
    parser.add_argument("--canonical-csv", default=None,
                        help="HCM-Real canonical CSV (real timestamps + observation_status)")
    parser.add_argument("--include-pt", action="store_true",
                        help="Explicitly mix legacy tensor checks with canonical checks (not a single-dataset score)")
    parser.add_argument("--interval-min", type=int, default=None,
                        help="Declared sampling interval in minutes (e.g. 60 for HCM-Real)")
    parser.add_argument("--window-len", type=int, default=None,
                        help="T_in + T_out in snapshots (e.g. 36)")
    parser.add_argument("--json-output", default=None,
                        help="JSON report path (default: next to the Markdown report)")
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="In chi tiết kết quả từng tiêu chí",
    )
    args = parser.parse_args()

    project_root = args.project_root
    output_path = args.output or os.path.join(
        project_root, "data", "results", "data_quality_report.md"
    )

    # ── Kiểm tra dữ liệu tồn tại ──
    # an explicit path that does not exist is a user error, never a silent fall-back to the legacy .pt
    if args.canonical_csv is not None and not os.path.isfile(args.canonical_csv):
        print(f"❌ --canonical-csv không tồn tại: {args.canonical_csv}")
        sys.exit(1)
    dataset_path = os.path.join(project_root, "data", "processed", "graph_dataset.pt")
    if args.canonical_csv is None and not os.path.exists(dataset_path):
        print(f"❌ Không tìm thấy {dataset_path}")
        print("   Hãy chạy 'python scripts/build_graph.py' trước.")
        sys.exit(1)

    # ── Chạy đánh giá ──
    print(f"\n🚀 Bắt đầu đánh giá chất lượng dữ liệu...")
    print(f"   Project root: {project_root}")
    print(f"   Output: {output_path}\n")

    assessor = DataQualityAssessor(
        project_root=project_root, canonical_csv=args.canonical_csv,
        freshness_kwargs={"interval_min": args.interval_min,
                          "window_len": args.window_len if args.window_len is not None else (9 if args.canonical_csv else None)},
        include_pt=args.include_pt,
    )
    report_data = assessor.run_all()

    # ── Verbose output ──
    if args.verbose:
        print("\n" + "=" * 60)
        print("  CHI TIẾT KẾT QUẢ")
        print("=" * 60)
        for key, result in report_data["results"].items():
            print(f"\n{'─' * 50}")
            print(f"📌 {result.name} — Score: {assessor._fmt(result.score)}")
            if result.warnings:
                for w in result.warnings:
                    print(f"   {w}")
            if result.info:
                for info_item in result.info:
                    print(f"   {info_item}")
            if result.details:
                import json as _json
                for dk, dv in result.details.items():
                    print(f"\n   [{dk}]")
                    if isinstance(dv, dict):
                        for k, v in dv.items():
                            if k in ("warnings",):
                                continue
                            print(f"     {k}: {v}")

    # ── Sinh Markdown report ──
    markdown = assessor.generate_markdown_report()

    # ── Lưu file ──
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    print(f"\n✅ Báo cáo đã được lưu tại: {output_path}")

    json_path = args.json_output or os.path.splitext(output_path)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(assessor.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"   JSON: {json_path}")

    for note in report_data.get("notes", []):
        print(f"   ⚠️ {note}")
    overall = report_data["overall_score"]
    cov = report_data["evaluation_coverage"]
    print(f"   Overall Score: {assessor._fmt(overall)} (measured {cov['measured']}/{cov['total']} criteria)")

    # ── Return code dựa trên quality ──
    if overall is None:
        print("\n⏸️ Không tiêu chí nào đo được — xem lý do trong báo cáo.")
        sys.exit(3)
    if overall < 0.5:
        print("\n🔴 Chất lượng dữ liệu THẤP — cần kiểm tra lại!")
        sys.exit(2)
    elif overall < 0.7:
        print("\n🟡 Chất lượng dữ liệu TRUNG BÌNH — cần cải thiện.")
    else:
        print("\n🟢 Chất lượng của các tiêu chí ĐO ĐƯỢC tốt "
              f"(coverage đánh giá {cov['measured']}/{cov['total']}).")

if __name__ == "__main__":
    main()
