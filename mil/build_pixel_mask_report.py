from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .utils import project_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build report.md from pixel-mask IoU re-evaluation CSVs.")
    parser.add_argument("--test-csv", type=Path, default=project_root() / "report_pixel_mask_test_metrics.csv")
    parser.add_argument("--multiseed-summary", type=Path, default=project_root() / "outputs_multiseed" / "pixel_mask_seed_summary.csv")
    parser.add_argument("--skipped-csv", type=Path, default=project_root() / "outputs_pixel_mask_eval" / "skipped_runs.csv")
    parser.add_argument(
        "--location-audit-csv",
        type=Path,
        default=project_root() / "outputs_pixel_mask_eval" / "dpt_tipsv2_pixel_per_sample_iou.csv",
    )
    parser.add_argument("--output", type=Path, default=project_root() / "report.md")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def value(row: dict[str, str], key: str) -> float:
    return float(row[key])


def fmt(x: Any, digits: int = 4) -> str:
    if x in ("", None):
        return ""
    return f"{float(x):.{digits}f}"


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    text = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    text.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return text


def sorted_by_test(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: value(row, "test_val_selected_iou_pos"), reverse=True)


def report_lines(
    rows: list[dict[str, str]],
    summary: list[dict[str, str]],
    skipped: list[dict[str, str]],
    location_audit: list[dict[str, str]],
) -> list[str]:
    main_rank = sorted_by_test(rows)
    weak = sorted_by_test([row for row in rows if row["group"] != "upperbound"])
    upper = sorted_by_test([row for row in rows if row["group"] == "upperbound"])
    multi = sorted(summary, key=lambda row: float(row["test_iou_mean"]), reverse=True)

    best_weak = weak[0]
    best_multi = multi[0]
    best_multi_weak = next(row for row in multi if row["group"] != "upperbound")
    best_pixel_upper = next(
        row
        for row in main_rank
        if row["source"] == "outputs_upperbound_dpt_mask/summary.json"
        and row["model"] == "dpt"
    )
    best_legacy_dpt = next(
        row
        for row in main_rank
        if row["source"] == "outputs_upperbound/summary.json"
        and row["encoder"] == "tipsv2"
        and row["model"] == "dpt"
    )
    best_legacy_patch = next(
        row
        for row in main_rank
        if row["source"] == "outputs_upperbound/summary.json"
        and row["encoder"] == "tipsv2"
        and row["model"] == "patchseg"
    )
    audit_pos = [row for row in location_audit if row.get("label") == "1"]
    if audit_pos:
        audit_ious = [float(row["dpt_iou"]) for row in audit_pos]
        audit_areas = [float(row["area_frac"]) for row in audit_pos]
        mean_iou = sum(audit_ious) / len(audit_ious)
        median_iou = sorted(audit_ious)[len(audit_ious) // 2]
        mean_area = sum(audit_areas) / len(audit_areas)
        area_iou_corr = ""
        if len(audit_pos) > 1:
            area_mean = mean_area
            iou_mean = mean_iou
            cov = sum((a - area_mean) * (iou - iou_mean) for a, iou in zip(audit_areas, audit_ious))
            area_var = sum((a - area_mean) ** 2 for a in audit_areas)
            iou_var = sum((iou - iou_mean) ** 2 for iou in audit_ious)
            if area_var > 0 and iou_var > 0:
                area_iou_corr = f"{cov / (area_var * iou_var) ** 0.5:.4f}"
    else:
        mean_iou = median_iou = mean_area = 0.0
        area_iou_corr = ""

    lines = [
        "# 약지도 MIL 기반 벼 병변 국소화 재평가 보고서: Pixel-Mask IoU 기준",
        "",
        "## 요약",
        "",
        "기존 리포트의 IoU 수치는 서로 다른 마스크 해상도 기준이 섞여 있었습니다. MIL 및 PatchSeg 계열은 patch/grid mask IoU로 평가된 반면, 일부 DPT 재실험은 pixel mask IoU로 평가되어 같은 표 안에서 직접 비교할 수 없는 상태였습니다. 이 리포트는 모든 저장 checkpoint를 다시 로드해 예측 heatmap/logit을 GT `pixel_mask` 해상도로 리사이즈한 뒤 동일한 pixel-mask IoU 기준으로 재측정한 결과입니다.",
        "",
        "핵심 결론은 이전보다 훨씬 보수적입니다. pixel-mask 기준에서 최고 약지도 MIL은 병변 후보 위치를 어느 정도 잡지만, 경계 품질을 주장할 수준은 아닙니다. 다중 시드 평균 기준 최고 약지도 MIL은 `tipsv2 / ABMIL / LoRA r=4`이며 test pixel IoU 평균은 **0.4240 ± 0.0282**입니다. pixel-mask로 직접 학습한 최고 DPT 상한선은 seed 42에서 **0.5668**이고, 다중 시드의 legacy DPT 재평가 평균은 **0.5013 ± 0.0221**입니다.",
        "",
        "## 수정된 평가 기준",
        "",
        "- 평가 단위: resized GT `pixel_mask`.",
        "- 예측 처리: MIL attention, PatchSeg logits, DPT logits를 모두 pixel mask 해상도로 bilinear resize 후 threshold 적용.",
        "- 임계값: validation positive pixel-mask IoU가 최대인 threshold를 선택하고 test에는 해당 threshold를 고정 적용.",
        "- 측정 범위: checkpoint가 존재한 112개 run. checkpoint가 없는 smoke run 1개만 제외.",
        "- 새 source of truth: `report_pixel_mask_test_metrics.csv`, `outputs_multiseed/pixel_mask_seed_summary.csv`.",
        "",
        "## 오염 원인",
        "",
        "기존 `mil/train.py`의 MIL 평가는 `batch[\"mask\"]`를 사용해 patch mask 기준 IoU를 계산했습니다. 기존 `mil/train_upperbound.py`는 DPT에는 `pixel_mask`, PatchSeg에는 `mask`를 쓰도록 분기되어 있어 상한선 결과도 동일 기준이 아니었습니다. 따라서 기존 `report_test_metrics.csv`의 “positive-mask IoU”는 pixel-mask IoU로 해석하면 안 됩니다.",
        "",
        "## 주요 결과",
        "",
    ]
    lines += table(
        ["Rank", "Source", "Method", "Test pixel IoU", "T_val", "Old val-selected IoU", "Delta"],
        [
            [
                idx,
                f"`{row['source']}`",
                row["method"],
                fmt(row["test_val_selected_iou_pos"]),
                fmt(row["test_val_selected_threshold"], 2),
                fmt(row["old_test_val_selected_iou_pos"]),
                fmt(row["delta_pixel_minus_old_val_selected"]),
            ]
            for idx, row in enumerate(main_rank[:20], 1)
        ],
    )
    lines += [
        "",
        "### 약지도 MIL 결과 해석",
        "",
    ]
    lines += table(
        ["Rank", "Method", "Test pixel IoU", "T_val", "Old val-selected IoU", "Delta"],
        [
            [
                idx,
                row["method"],
                fmt(row["test_val_selected_iou_pos"]),
                fmt(row["test_val_selected_threshold"], 2),
                fmt(row["old_test_val_selected_iou_pos"]),
                fmt(row["delta_pixel_minus_old_val_selected"]),
            ]
            for idx, row in enumerate(weak[:15], 1)
        ],
    )
    lines += [
        "",
        f"약지도 MIL의 seed-42 최고값은 **{best_weak['method']} = {fmt(best_weak['test_val_selected_iou_pos'])} @ {fmt(best_weak['test_val_selected_threshold'], 2)}**입니다. 기존 patch/grid 기준 최고값 0.6149와 비교하면 pixel-mask 기준에서는 **{fmt(best_weak['delta_pixel_minus_old_val_selected'])}** 낮습니다. 따라서 이전 결론의 “상당 수준의 위치 탐지” 표현은 과장입니다.",
        "",
        "### 지도 학습 상한선 재해석",
        "",
    ]
    lines += table(
        ["Model source", "Method", "Test pixel IoU", "T_val", "Old val-selected IoU", "Delta"],
        [
            [
                f"`{row['source']}`",
                row["method"],
                fmt(row["test_val_selected_iou_pos"]),
                fmt(row["test_val_selected_threshold"], 2),
                fmt(row["old_test_val_selected_iou_pos"]),
                fmt(row["delta_pixel_minus_old_val_selected"]),
            ]
            for row in upper[:12]
        ],
    )
    lines += [
        "",
        f"pixel-mask로 직접 학습한 `outputs_upperbound_dpt_mask`의 최고 run은 **{best_pixel_upper['method']} = {fmt(best_pixel_upper['test_val_selected_iou_pos'])} @ {fmt(best_pixel_upper['test_val_selected_threshold'], 2)}**입니다. 반면 기존 legacy `outputs_upperbound`의 tipsv2 DPT는 patch/grid 기준으로는 0.7249였지만 pixel-mask 재평가에서는 **{fmt(best_legacy_dpt['test_val_selected_iou_pos'])}**로 내려갑니다. PatchSeg도 **{fmt(best_legacy_patch['test_val_selected_iou_pos'])}**입니다.",
        "",
        "### 다중 시드 TIPSv2 요약",
        "",
    ]
    lines += table(
        ["Method", "n", "Mean test pixel IoU", "Std", "Min", "Max", "Threshold mode"],
        [
            [
                row["method"],
                row["n"],
                fmt(row["test_iou_mean"]),
                fmt(row["test_iou_std"]),
                fmt(row["test_iou_min"]),
                fmt(row["test_iou_max"]),
                fmt(row["test_threshold_mode"], 2),
            ]
            for row in multi
        ],
    )
    lines += [
        "",
        f"다중 시드에서는 **{best_multi['method']}**가 평균 {fmt(best_multi['test_iou_mean'])}로 가장 높고, 약지도만 보면 **{best_multi_weak['method']}**가 평균 {fmt(best_multi_weak['test_iou_mean'])}입니다. DPT와 최고 약지도 평균의 격차는 **{float(best_multi['test_iou_mean']) - float(best_multi_weak['test_iou_mean']):.4f} IoU**입니다.",
        "",
        "## 위치 Mask Noise 점검",
        "",
        "이미지 단위 label과 mask 존재 여부는 일치하므로, 현재 더 의심되는 지점은 bag-level label noise가 아니라 병변 위치 mask의 정밀도입니다. test positive 기준 DPT upper-bound의 per-sample IoU를 보면 작은 mask에서 실패가 집중되고, mask area와 IoU의 상관이 양수입니다. 이는 병변이 매우 작거나 경계가 조각난 경우 몇 픽셀의 위치/경계 차이만으로 pixel IoU가 크게 떨어질 수 있음을 의미합니다.",
        "",
        "반대로 기존 grid/patch-mask IoU가 높게 나온 이유는 이 annotation noise를 어느 정도 흐린눈으로 봐주기 때문으로 해석하는 것이 자연스럽습니다. GT mask를 patch grid로 max-pool/downsample하면 작은 병변은 token cell 전체로 팽창하고, 경계의 몇 픽셀 오차도 같은 cell 안에서는 벌점이 크게 줄어듭니다. 따라서 grid IoU는 실제 pixel-level segmentation 품질이라기보다 coarse localization 또는 tolerance metric에 가깝습니다.",
        "",
        f"- test positive n: {len(audit_pos)}",
        f"- tipsv2 DPT per-sample mean IoU: {mean_iou:.4f}",
        f"- tipsv2 DPT per-sample median IoU: {median_iou:.4f}",
        f"- test positive mean mask area fraction: {mean_area:.4f}",
        f"- corr(mask area fraction, DPT IoU): {area_iou_corr or 'n/a'}",
        "",
        "따라서 낮은 pixel-mask IoU를 전부 모델 성능 부족으로 해석하면 안 됩니다. 특히 UB도 0.56 수준에서 멈추는 것은 mask annotation의 위치/경계 noise, 아주 작은 병변, patch-token 해상도 한계가 함께 작용했을 가능성이 큽니다. 리포트의 주장은 `weak localization / candidate evidence`로 제한하고, segmentation 품질 평가는 아래 audit sheet의 의심 샘플을 재라벨링하거나 soft/dilated mask 기준으로 sensitivity check를 한 뒤 확정하는 편이 안전합니다.",
        "",
        "### Tiny positive mask audit",
        "",
        "![Tiny positive mask audit](figures/mask_audit_tiny_positive_masks.png)",
        "",
        "### Worst DPT/GT overlap audit",
        "",
        "![Worst DPT/GT overlap audit](figures/mask_audit_dpt_worst_test.png)",
        "",
        "## 갱신된 Figures",
        "",
    ]
    figures = [
        ("Seed-42 ranking", "figures/seed42_experiment_ranking_top24.png"),
        ("Weak MIL ranking", "figures/weak_mil_results_seed42.png"),
        ("Multi-seed mean/std", "figures/multiseed_iou_mean_std.png"),
        ("Upper-bound gap", "figures/upper_bound_gap_multiseed.png"),
        ("Threshold sensitivity", "figures/threshold_sensitivity_seed42.png"),
        ("Seed-42 vs multi-seed", "figures/seed42_vs_multiseed_mean.png"),
    ]
    for title, path in figures:
        lines += [f"### {title}", "", f"![{title}]({path})", ""]

    lines += [
        "## 재현 명령어",
        "",
        "```bash",
        "uv run python -m mil.evaluate_pixel_mask --output-dir outputs_pixel_mask_eval --device auto",
        "uv run python scripts/audit_label_mask_quality.py",
        "uv run python scripts/audit_mask_location_noise.py",
        "uv run python -m mil.build_pixel_mask_report",
        "uv run python scripts/plot_experiment_results.py",
        "```",
        "",
        "## 파일 산출물",
        "",
        "- `report_pixel_mask_test_metrics.csv`: seed-42/main report용 pixel-mask 재평가 결과.",
        "- `outputs_multiseed/pixel_mask_seed_results.csv`: multi-seed run별 pixel-mask 결과.",
        "- `outputs_multiseed/pixel_mask_seed_summary.csv`: multi-seed 평균/표준편차.",
        "- `outputs_pixel_mask_eval/summary.md`: 전체 112개 run 재평가 요약.",
        "- `outputs_pixel_mask_eval/mask_location_noise_audit.md`: 위치 mask noise 의심 샘플 요약.",
        "- `outputs_pixel_mask_eval/dpt_tipsv2_pixel_per_sample_iou.csv`: tipsv2 DPT test sample별 pixel IoU.",
        "",
    ]
    if skipped:
        lines += ["## 제외된 Run", ""]
        lines += table(
            ["Source", "Run", "Reason"],
            [
                [
                    row["source"],
                    f"{row['encoder']} / {row['model']} / {row['tuning']} / seed {row['seed']}",
                    row["reason"],
                ]
                for row in skipped
            ],
        )
        lines += [""]
    lines += [
        "## 수정된 결론",
        "",
        "이 실험은 이미지 레벨 레이블만으로 병변 후보 영역을 어느 정도 찾을 수 있다는 정도까지만 뒷받침합니다. pixel-mask 기준 경계 품질은 기존 리포트보다 낮으며, 약지도 MIL을 segmentation 성능으로 주장하면 안 됩니다. 또한 현재 GT는 bag-level label로는 일관적이지만 위치 mask 자체에는 annotation noise가 섞였을 가능성이 큽니다. 방어 가능한 표현은 “weak localization / candidate evidence”이고, 실제 경계 품질을 목표로 하면 위치 mask audit, 재라벨링, soft/dilated IoU sensitivity check, 또는 pixel-mask supervision을 포함한 별도 학습이 필요합니다.",
        "",
    ]
    return lines


def main() -> None:
    args = parse_args()
    rows = read_csv(args.test_csv)
    summary = read_csv(args.multiseed_summary)
    skipped = read_csv(args.skipped_csv)
    location_audit = read_csv(args.location_audit_csv)
    if not rows:
        raise FileNotFoundError(f"No rows found in {args.test_csv}")
    if not summary:
        raise FileNotFoundError(f"No rows found in {args.multiseed_summary}")
    args.output.write_text("\n".join(report_lines(rows, summary, skipped, location_audit)), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
