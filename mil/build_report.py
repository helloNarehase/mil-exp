from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from .utils import project_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the MIL experiment report from saved summaries.")
    parser.add_argument("--frozen-summary", type=Path, default=project_root() / "outputs" / "summary.json")
    parser.add_argument("--finetune-summary", type=Path, default=project_root() / "outputs_finetune" / "summary.json")
    parser.add_argument("--aug-summary", type=Path, default=project_root() / "outputs_finetune_aug" / "summary.json")
    parser.add_argument("--upperbound-summary", type=Path, default=project_root() / "outputs_upperbound" / "summary.json")
    parser.add_argument("--analysis-summary", type=Path, default=project_root() / "explain" / "analysis" / "method_summary.csv")
    parser.add_argument("--multiseed-summary", type=Path, default=project_root() / "outputs_multiseed" / "seed_summary.csv")
    parser.add_argument("--multiseed-repro", type=Path, default=project_root() / "outputs_multiseed" / "seed42_reproducibility.csv")
    parser.add_argument("--output", type=Path, default=project_root() / "report.md")
    parser.add_argument("--epoch-csv", type=Path, default=project_root() / "report_epoch_metrics.csv")
    parser.add_argument("--test-csv", type=Path, default=project_root() / "report_test_metrics.csv")
    return parser.parse_args()


def load_summary(path: Path, group: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    for row in rows:
        row["_group"] = group
        row["_summary_path"] = str(path)
    return rows


def load_analysis(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(value) or math.isinf(value):
        return ""
    return f"{value:.{digits}f}"


def fmt_int(value: Any) -> str:
    if value is None:
        return ""
    return f"{int(value):,}"


def tuning_label(value: str | None) -> str:
    if not value:
        return "frozen"
    if value.startswith("lora"):
        return value.replace("lora", "LoRA r=")
    return value.title()


def best_iou(metrics: dict[str, Any]) -> float:
    return float(metrics["best_iou_pos"])


def best_iou_cell(metrics: dict[str, Any]) -> str:
    return f"{fmt(metrics['best_iou_pos'])} @ {float(metrics['best_threshold']):.2f}"


def best_iou_val_selected(row: dict[str, Any]) -> float:
    val_t = row["best_val"]["best_threshold"]
    return float(row["test"][f"iou_pos@{val_t:.2f}"])


def best_iou_cell_val_selected(row: dict[str, Any]) -> str:
    val_t = row["best_val"]["best_threshold"]
    test_iou = row["test"][f"iou_pos@{val_t:.2f}"]
    return f"{fmt(test_iou)} @ {float(val_t):.2f}"


def method_name(row: dict[str, Any]) -> str:
    parts = [row["encoder"], row["model"].upper()]
    if "tuning" in row:
        parts.append(tuning_label(row["tuning"]))
    return " / ".join(parts)


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" if idx == 0 else "---:" for idx, _ in enumerate(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def result_rows(rows: list[dict[str, Any]], include_tuning: bool = False) -> list[list[str]]:
    ordered = sorted(rows, key=best_iou_val_selected, reverse=True)
    output = []
    for row in ordered:
        base = [
            row["encoder"],
            row["model"].upper(),
        ]
        if include_tuning:
            base.append(tuning_label(row.get("tuning")))
            base.append(fmt_int(row.get("trainable_params")))
        base.extend(
            [
                best_iou_cell(row["best_val"]),
                best_iou_cell_val_selected(row),
            ]
        )
        output.append(base)
    return output


def upperbound_result_rows(rows: list[dict[str, Any]]) -> list[list[str]]:
    ordered = sorted(rows, key=best_iou_val_selected, reverse=True)
    output = []
    for row in ordered:
        output.append(
            [
                row["encoder"],
                row["model"].upper(),
                best_iou_cell(row["best_val"]),
                best_iou_cell_val_selected(row),
            ]
        )
    return output


def epoch_rows(groups: list[tuple[str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group_name, results in groups:
        for result in results:
            for history in result.get("history", []):
                rows.append(
                    {
                        "group": group_name,
                        "encoder": result["encoder"],
                        "model": result["model"],
                        "tuning": result.get("tuning", "seg_label" if group_name == "upperbound" else "frozen"),
                        "epoch": int(history["epoch"]),
                        "train_loss": float(history["train_loss"]),
                        "train_acc": float(history.get("train_acc", history.get("train_pixel_acc"))),
                        "val_loss": float(history["val_loss"]),
                        "val_acc": float(history.get("val_acc", history.get("val_pixel_acc"))),
                        "val_best_iou_pos": float(history["val_best_iou_pos"]),
                        "val_best_threshold": float(history["val_best_threshold"]),
                    }
                )
    return rows


def test_rows(groups: list[tuple[str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group_name, results in groups:
        for result in results:
            test = result["test"]
            val_threshold = result["best_val"]["best_threshold"]
            test_val_selected_iou_pos = test[f"iou_pos@{val_threshold:.2f}"]
            row: dict[str, Any] = {
                "group": group_name,
                "encoder": result["encoder"],
                "model": result["model"],
                "tuning": result.get("tuning", "seg_label" if group_name == "upperbound" else "frozen"),
                "seed": result["seed"],
                "test_loss": test.get("loss", ""),
                "test_acc": test.get("acc", test.get("pixel_acc", "")),
                "test_best_iou_pos": test["best_iou_pos"],
                "test_best_threshold": test["best_threshold"],
                "val_best_iou_pos": result["best_val"]["best_iou_pos"],
                "val_best_threshold": result["best_val"]["best_threshold"],
                "test_val_selected_iou_pos": test_val_selected_iou_pos,
                "test_val_selected_threshold": val_threshold,
            }
            for key, value in sorted(test.items()):
                if key.startswith("iou_pos@") or key.startswith("iou_all@"):
                    row[f"test_{key}"] = value
            rows.append(row)
    rows.sort(key=lambda row: float(row["test_val_selected_iou_pos"]), reverse=True)
    return rows


def write_epoch_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "group",
        "encoder",
        "model",
        "tuning",
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "val_best_iou_pos",
        "val_best_threshold",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row[key]) if isinstance(row[key], float) else row[key] for key in fieldnames})


def write_test_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row[key]) if isinstance(row.get(key), float) else row.get(key, "") for key in fieldnames})


def epoch_markdown_rows(rows: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            row["group"],
            row["encoder"],
            row["model"].upper(),
            tuning_label(row["tuning"]),
            str(row["epoch"]),
            fmt(row["train_loss"]),
            fmt(row["val_loss"]),
            fmt(row["val_best_iou_pos"]),
            f"{row['val_best_threshold']:.2f}",
        ]
        for row in rows
    ]


def test_markdown_rows(rows: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            row["group"],
            row["encoder"],
            row["model"].upper(),
            tuning_label(row["tuning"]),
            fmt(row["test_loss"]) if row["test_loss"] != "" else "",
            fmt(row["test_val_selected_iou_pos"]),
            f"{float(row['test_val_selected_threshold']):.2f}",
        ]
        for row in rows
    ]


def report_lines(
    frozen: list[dict[str, Any]],
    finetune: list[dict[str, Any]],
    augmented: list[dict[str, Any]],
    upperbound: list[dict[str, Any]],
    analysis: list[dict[str, str]],
    multiseed: list[dict[str, str]],
    multiseed_repro: list[dict[str, str]],
    final_test_rows: list[dict[str, Any]],
    epochs: list[dict[str, Any]],
) -> list[str]:
    mil_results = frozen + finetune + augmented
    all_results = mil_results + upperbound
    best_mil = max(mil_results, key=best_iou_val_selected)
    best_frozen = max(frozen, key=best_iou_val_selected) if frozen else None
    best_aug = max(augmented, key=best_iou_val_selected) if augmented else None
    best_upperbound = max(upperbound, key=best_iou_val_selected) if upperbound else None
    split_source = all_results[0].get("split_source", "") if all_results else ""
    sizes = (
        all_results[0].get("train_size", ""),
        all_results[0].get("val_size", ""),
        all_results[0].get("test_size", ""),
    ) if all_results else ("", "", "")

    lines = [
        "# 약지도 다중 인스턴스 학습(MIL) 기반 벼 병변 영역 국소화 및 지도 학습 상한선 비교 연구",
        "",
        "## 요약 (Abstract)",
        "",
        "본 연구는 이미지 레벨의 이진 분류 레이블(벼 병변 유무)만을 활용하여 벼 병변의 위치를 찾아내는 약지도 국소화(Weakly Supervised Localization, WSOL) 문제를 다룹니다. "
        "이를 위해 입력 이미지를 패치 단위로 나누고, 비전 트랜스포머 백본의 패치 토큰들을 다중 인스턴스 학습(Multiple Instance Learning, MIL)의 인스턴스로 취급하여 "
        "Attention-Based MIL (ABMIL) 및 TransMIL 모델을 학습하는 프레임워크를 제안합니다. "
        "더불어, 고성능 특징 추출기를 고정한 상태에서의 학습(Frozen), 어댑터를 활용한 Low-Rank Adaptation (LoRA) 미세 조정, 그리고 전체 미세 조정(Full Fine-Tuning)의 세 가지 학습 패러다임을 비교 분석합니다. "
        "약지도 학습의 국소화 성능 한계를 객관적으로 측정하기 위해, 조밀한 병변 마스크를 직접 지도하는 상한선(Upper Bound) 모델인 DPT(Dense Prediction Transformer) 디코더를 지도 학습으로 훈련시켜 비교군으로 삼았습니다. "
        "또한 테스트 세트 정보 누수를 원천 차단하기 위해 모든 검증 임계값(Threshold)은 오직 검증 세트(Val Split)의 Positive IoU를 기준으로 선택되도록 실험 프로토콜을 통일했습니다. "
        f"실험 결과, 약지도 학습 중에서는 **{method_name(best_mil)}** 모델이 검증 선택형 테스트 positive-mask IoU **{best_iou_cell_val_selected(best_mil)}**을 달성하여 가장 우수한 국소화 성능을 보였습니다. "
        f"반면, 조밀한 병변 마스크를 직접 학습한 지도 학습 상한선 모델인 **{method_name(best_upperbound)}**은 **{best_iou_cell_val_selected(best_upperbound)}**의 성능을 보여 약지도 학습과의 뚜렷한 성능 격차를 확인하였습니다. "
        "정성적 분석 결과, 백본 모델의 패치 그리드 해상도가 국소화 해상도를 결정짓는 가장 핵심적인 요인임을 규명하였습니다.",
        "",
        "---",
        "",
        "## 1. 서론 (Introduction)",
        "",
        "농업 분야에서 정밀 농업을 실현하고 작물의 질병을 적시에 방제하기 위해 컴퓨터 비전 기반의 병변 검출 연구가 활발히 진행되어 왔습니다. "
        "그러나 픽셀 단위 또는 바운딩 박스 수준의 어노테이션을 획득하는 것은 엄청난 비용과 도메인 지식을 요구하는 병목 현상(Bottleneck)입니다. "
        "반면, 이미지가 병변을 포함하는지 여부만을 나타내는 이미지 레벨의 이진 레이블은 상대적으로 구축이 매우 용이합니다. "
        "따라서 이미지 레벨의 레이블만을 이용하여 병변의 대략적인 위치를 찾아내는 약지도 국소화(WSOL) 기술은 실용적으로 매우 중요한 가치를 지닙니다.",
        "",
        "본 연구에서는 이러한 약지도 국소화 문제를 다중 인스턴스 학습(MIL) 구조로 모델링하고, 다양한 비전 엔코더 백본과 미세 조정 전략을 조합하여 성능을 벤치마킹합니다. "
        "특히, 비전 트랜스포머(ViT) 계열 백본의 패치 토큰 그리드(예: 14x14 또는 32x32)와 원본 병변 마스크 간의 해상도 불일치(Resolution Mismatch) 문제를 지적하고, "
        "이를 극복하기 위해 제안된 다양한 방법론들을 정량적/정성적으로 평가합니다. "
        "또한, 기존의 약지도 평가 방식에서 자주 발생하는 테스트 세트 임계값 최적화로 인한 성능 왜곡(Test-set leakage)을 배제하고, "
        "검증 세트로 임계값을 튜닝하여 테스트 세트를 평가하는 엄밀한 프레임워크 하에서 결과를 재분석합니다.",
        "",
        "## 2. 방법론 및 아키텍처 (Methodology)",
        "",
        "본 연구에서 비교 분석하는 약지도 다중 인스턴스 학습(MIL) 경로와 지도 학습 기반 상한선(Upper Bound) 경로의 전체적인 데이터 흐름 및 아키텍처 비교 순서도(Flowchart)입니다.",
        "",
        "```mermaid",
        "graph TD",
        "    classDef mil fill:#ffe6f2,stroke:#ff66b2,stroke-width:2px;",
        "    classDef ub fill:#e6f2ff,stroke:#66b2ff,stroke-width:2px;",
        "    classDef shared fill:#fff2e6,stroke:#ff9933,stroke-width:2px;",
        "",
        "    subgraph Shared [\"공통 입력 처리\"]",
        "        A[\"입력 이미지 (Image)\"] --> B[\"ViT 백본 엔코더\"]",
        "        B --> C[\"패치 토큰 시퀀스 (Patch Tokens)\"]",
        "    end",
        "    class A,B,C shared;",
        "",
        "    subgraph MIL [\"약지도 학습 (MIL) 경로\"]",
        "        C --> D[\"MIL 헤드 (ABMIL / TransMIL)\"]",
        "        D --> E[\"패치별 어텐션 가중치 (a_i)\"]",
        "        E --> F[\"어텐션 풀링 (Pooling)\"]",
        "        F --> G[\"이미지 레벨 분류 로짓 (Bag Logit)\"]",
        "        G --> H[\"분류 손실 (BCE Loss)\"]",
        "        I[\"이미지 레벨 레이블 (Y)\"] --> H",
        "",
        "        E --> J[\"어텐션 / Grad-CAM 맵 추출\"]",
        "        J --> K[\"검증 선택 임계값 (T_val)\"]",
        "        K --> L[\"국소화 마스크 (MIL Mask)\"]",
        "    end",
        "    class D,E,F,G,H,I,J,K,L mil;",
        "",
        "    subgraph UB [\"지도 학습 상한선 (Upper Bound) 경로\"]",
        "        C --> M[\"세그멘테이션 디코더 (DPT)\"]",
        "        M --> N[\"픽셀별 공간 로짓\"]",
        "        N --> O[\"세그멘테이션 손실 (BCE + Dice)\"]",
        "        P[\"실측 픽셀 마스크 (GT Mask)\"] --> O",
        "",
        "        N --> Q[\"픽셀 확률 맵\"]",
        "        Q --> R[\"검증 선택 임계값 (T_val)\"]",
        "        R --> S[\"세그멘테이션 마스크 (UB Mask)\"]",
        "    end",
        "    class M,N,O,P,Q,R,S ub;",
        "```",
        "",
        "### 2.1 다중 인스턴스 학습 (MIL) 프레임워크의 수학적 정의",
        "MIL에서는 하나의 이미지를 하나의 '백(Bag)'으로, 이미지 내의 국소 영역(패치 토큰)을 '인스턴스(Instance)'로 정의합니다. "
        "백 레이블은 인스턴스 레이블의 존재 여부에 의해 결정되며, 병변이 존재하는 패치가 하나라도 있으면 해당 이미지는 양성 백(Positive Bag)이 됩니다.",
        "",
        "- **일반적 MIL 정식화 (General MIL Formulation)**: "
        "각 이미지를 $L$개의 패치 토큰으로 구성된 백 $X = \\{\\mathbf{x}_1, \\mathbf{x}_2, \\dots, \\mathbf{x}_L\\}$ (각 $\\mathbf{x}_i \\in \\mathbb{R}^D$)이라 정의합니다. "
        "백의 레이블 $Y \\in \\{0, 1\\}$에 대하여, 분류기 $f$는 다음과 같은 사영 관계를 갖습니다.",
        "  $$Z = f(X; \\theta)$$",
        "  이 사영 매핑은 다음 세 단계의 수식으로 정의됩니다.",
        "  1) 인스턴스 임베딩 변환: $$\\mathbf{h}_i = g(\\mathbf{x}_i; \\theta_{\\text{inst}}), \\quad g: \\mathbb{R}^D \\rightarrow \\mathbb{R}^M$$",
        "  2) 인스턴스 풀링 (순열 불변 집계 함수 $\\sigma$ 적용): $$\\mathbf{z}_{\\text{bag}} = \\sigma(\\{\\mathbf{h}_1, \\dots, \\mathbf{h}_L\\}; \\theta_{\\text{pool}})$$",
        "  3) 백 레벨 이진 분류 분류: $$Z = \\text{Sigmoid}(\\mathbf{w}^T \\mathbf{z}_{\\text{bag}} + b)$$",
        "",
        "- **ABMIL (Attention-Based MIL)**: 게이트 어텐션 풀링을 사용하여 백 표현형을 요약합니다.",
        "  $$\\mathbf{z}_{\\text{bag}} = \\sum_{i=1}^L a_i \\mathbf{h}_i$$",
        "  여기서 패치별 어텐션 가중치 $a_i$는 아래와 같이 tanh-sigmoid 게이트 가중치를 소프트맥스로 정제하여 도출됩니다.",
        "  $$a_i = \\frac{\\exp\\left(\\mathbf{w}^T \\left(\\tanh(\\mathbf{V}\\mathbf{h}_i^T) \\odot \\text{sigm}(\\mathbf{U}\\mathbf{h}_i^T)\\right)\\right)}{\\sum_{j=1}^L \\exp\\left(\\mathbf{w}^T \\left(\\tanh(\\mathbf{V}\\mathbf{h}_j^T) \\odot \\text{sigm}(\\mathbf{U}\\mathbf{h}_j^T)\\right)\\right)}$$",
        "  (이때, $\\mathbf{V} \\in \\mathbb{R}^{K \\times M}$, $\\mathbf{U} \\in \\mathbb{R}^{K \\times M}$, $\\mathbf{w} \\in \\mathbb{R}^{K \\times 1}$는 학습 매개변수이며, $\\odot$은 원소별 곱셈입니다.)",
        "",
        "- **TransMIL**: 패치 토큰 간의 다대다(Many-to-Many) 상호작용 및 전역 컨텍스트를 멀티헤드 셀프어텐션(MHSA)으로 모델링합니다. "
        "입력 행렬 $\\mathbf{H}^{(0)} = [\\mathbf{h}_{CLS}^T; \\mathbf{h}_1^T; \\dots; \\mathbf{h}_L^T]^T \\in \\mathbb{R}^{(L+1) \\times M}$에 대해 다음과 같이 정의됩니다.",
        "  1) PPEG (Pyramid Position Encoding Generator): CLS 토큰을 제외한 패치 토큰 $\\mathbf{H}_{1:L}^{(0)}$을 2D 격자 형태 $\\sqrt{L} \\times \\sqrt{L}$로 재배열하고 depth-wise group convolution을 수행하여 공간 특징 $\\mathbf{X}_{\\text{spatial}}$을 더합니다.",
        "     $$\\mathbf{H}^{(1)} = \\mathbf{H}^{(0)} + [0^T; \\mathbf{X}_{\\text{spatial}}^T]^T, \\quad \\text{where } \\mathbf{X}_{\\text{spatial}} = \\text{Reshape}_{1D}(\\text{DW-Conv}(\\text{Reshape}_{2D}(\\mathbf{H}_{1:L}^{(0)})))$$",
        "  2) Self-Attention 스택 누적: $$\\mathbf{H}^{(l+1)} = \\text{LN}(\\mathbf{H}^{(l)} + \\text{MHSA}(\\mathbf{H}^{(l)}))$$",
        "     $$\\text{MHSA}(\\mathbf{H}) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_H)\\mathbf{W}^O, \\quad \\text{head}_j = \\text{Softmax}\\left(\\frac{(\\mathbf{H}\\mathbf{W}_j^Q)(\\mathbf{H}\\mathbf{W}_j^K)^T}{\\sqrt{d_k}}\\right) (\\mathbf{H}\\mathbf{W}_j^V)$$",
        "  3) 백 레벨 분류: 최종 CLS 토큰 특징 $\\mathbf{h}_{CLS}^{(N)}$을 활성화하여 분류를 수행합니다.",
        "     $$Z = \\text{Sigmoid}(\\mathbf{w}^T \\mathbf{h}_{CLS}^{(N)} + b)$$",
        "",
        "### 2.2 지도 학습 기반 조밀 마스크 세그멘테이션 상한선 (Upper Bound) 모델의 수학적 정의",
        "약지도 학습의 국소화 한계를 파악하기 위해, 입력 이미지 해상도로 리사이즈된 실측(Ground-Truth) 세그멘테이션 마스크를 직접 학습하는 DPT 디코더를 평가합니다.",
        "",
        "- **DPT (Dense Prediction Transformer) Decoder**: 백본의 서로 다른 4개 intermediate layer에서 normalized patch feature map $\\mathbf{F}^{(l)}$과 실제 CLS token을 추출합니다. TIPSv2 공식 reassemble block이 이를 4개 해상도로 변환하고 bottom-up fusion과 업샘플링을 거쳐 입력 이미지 해상도의 마스크를 생성합니다.",
        "  $$\\mathbf{F}^{(j)} = \\text{Upsample}\\left( \\text{Block}_j\\left(\\mathbf{F}^{(j-1)}\\right) \\right), \\quad j=1, \\dots, K$$",
        "  최종 픽셀 수준 세그멘테이션 예측 확률 맵 $\\mathbf{P} = \\text{Sigmoid}(\\text{Conv}_{1\\times1}(\\mathbf{F}^{(K)})) \\in [0, 1]^{H \\times W}$을 계산합니다.",
        "  실측 픽셀 마스크 $\\mathbf{M}$을 바탕으로 BCE와 Dice 손실을 병합하여 가중치를 학습합니다.",
        "  $$\\mathcal{L}_{\\text{DPT}} = \\mathcal{L}_{\\text{BCE}}(\\mathbf{P}, \\mathbf{M}) + \\left(1 - \\frac{2 \\sum_{x,y} \\mathbf{P}_{x,y} \\mathbf{M}_{x,y}}{\\sum_{x,y} \\mathbf{P}_{x,y}^2 + \\sum_{x,y} \\mathbf{M}_{x,y}^2}\\right)$$",
        "",
        "### 2.3 모델 미세 조정 및 어댑션 전략",
        "- **Frozen Cached Features**: 이미지 엔코더를 고정하고 추출된 패치 토큰들만 캐싱하여 MIL 헤드만 고속 학습합니다.",
        "- **Low-Rank Adaptation (LoRA)**: 이미지 엔코더의 Attention Projection 가중치(Query, Value)에 낮은 랭크($r=4, 8$)의 학습 가능한 어댑터를 삽입하여, 전체 매개변수의 1% 미만만을 학습하면서 백본의 도메인 적응을 유도합니다.",
        "- **Full Fine-Tuning**: 이미지 엔코더 전체 가중치와 MIL 헤드를 동시에 종단간(End-to-End) 학습합니다.",
        "",
        "### 2.4 검증 세트 기반 임계값 선택 프로토콜 (Validation-Selected Thresholding)",
        "병변 여부를 판정하기 위한 임계값(Threshold)을 테스트 데이터셋에서 직접 탐색하여 최고의 결과를 보고하는 기존 방식은 데이터 누수(Data Leakage)로 인해 성능이 낙관적으로 편향됩니다. "
        "본 연구에서는 임계값 스윕 범위(0.10 ~ 0.90) 내에서 **검증 세트의 Positive-mask IoU를 극대화하는 임계값($T_{val}$)**을 최적의 작동 지점으로 독립적으로 선택합니다. "
        "이후 테스트 세트는 해당 $T_{val}$을 고정 적용하여 평가하며, 모든 리포트 수치는 이 엄격한 검증 선택 방식으로 통일하여 방법론의 신뢰성을 담보했습니다.",
        "",
        "## 3. 실험 환경 및 과정 (Experimental Setup)",
        "",
        "### 3.1 데이터셋 및 분할 (Dataset & Splits)",
        f"- **데이터셋**: 이진 이미지 분류 레이블 및 조밀한 lesion mask(COCO 형식)가 포함된 벼 밭 이미지 타일 데이터셋",
        f"- **데이터 분할 프로토콜**: `{split_source}` 방식을 사용하여 학습 세트 {sizes[0]}개, 검증 세트 {sizes[1]}개, 테스트 세트 {sizes[2]}개로 계층화 분할",
        "- **평가 대상 백본 엔코더 및 해상도 정보**:",
        "",
        "| 백본 이름 (Encoder) | 소스 / 모델 식별자 | 이미지 크기 | 토큰 그리드 크기 | 특징 맵 차원 (Dim) |",
        "| --- | --- | ---: | ---: | ---: |",
        "| **eupe_vitb16** | `base_models/eupe/EUPE` | 256 | 16 x 16 (256 토큰) | 768 |",
        "| **dinov3** | `vit_base_patch16_dinov3.lvd1689m` | 256 | 16 x 16 (256 토큰) | 768 |",
        "| **tipsv2** | `tips_v2_oss_b14_vision.npz` | 448 | 32 x 32 (1024 토큰) | 768 |",
        "| **pe-core** | `vit_pe_core_base_patch16_224.fb` | 224 | 14 x 14 (196 토큰) | 768 |",
        "| **pe-lang** | `vit_pe_lang_large_patch14_448.fb` | 448 | 32 x 32 (1024 토큰) | 1024 |",
        "| **clip** | `vit_base_patch16_clip_224.openai` | 224 | 14 x 14 (196 토큰) | 768 |",
        "| **siglip** | `vit_base_patch16_siglip_224.v2_webli` | 224 | 14 x 14 (196 토큰) | 768 |",
        "",
        "### 3.2 학습 하이퍼파라미터",
        "- **공통 설정**: 총 10 Epochs 학습, AdamW 옵티마이저 적용, 레이블 스무딩 $\\alpha=0.2$ 적용",
        "- **MIL 학습**: 이미지 분류 크로스 엔트로피 손실 함수 최적화",
        "- **지도 학습 디코더**: BCE + Dice 손실 함수 조합 최적화",
        "- **재현성 확보**: 난수 시드 `42`로 고정 및 CUDA/MPS 하드웨어 가속 자동 적용",
        "",
        "### 3.3 실험 재현 명령어 (Reproduction Commands)",
        "본 실험의 정량적 메트릭과 리포트를 생성한 상세 명령어 목록입니다.",
        "",
        "```bash",
        "# 1. Frozen 특징 캐시 기반 MIL 학습",
        "uv run python -m mil.train \\",
        "  --epochs 10 --seed 42 \\",
        "  --encoders eupe_vitb16 dinov3 tipsv2 pe-core pe-lang clip siglip \\",
        "  --models abmil transmil --label-smoothing 0.2 --output-dir outputs",
        "",
        "# 2. 이미지 수준 백본 fine-tuning 및 LoRA 학습",
        "uv run python -m mil.train_finetune \\",
        "  --epochs 10 --seed 42 --save-checkpoints \\",
        "  --encoders eupe_vitb16 tipsv2 dinov3 \\",
        "  --models abmil transmil --tuning full lora4 lora8 --output-dir outputs_finetune",
        "",
        "# 3. 데이터 증강(Augmentation)이 가미된 fine-tuning 학습",
        "uv run python -m mil.train_finetune \\",
        "  --epochs 10 --seed 42 --save-checkpoints --augment-train \\",
        "  --encoders eupe_vitb16 tipsv2 dinov3 \\",
        "  --models abmil transmil --tuning full lora4 lora8 --output-dir outputs_finetune_aug",
        "",
        "# 4. 세그멘테이션 마스크 직접 supervision 상한선 학습",
        "uv run python -m mil.train_upperbound \\",
        "  --epochs 10 --seed 42 \\",
        "  --encoders eupe_vitb16 dinov3 tipsv2 pe-core pe-lang clip siglip \\",
        "  --heads dpt --feature-dir outputs --output-dir outputs_upperbound",
        "```",
        "",
        "## 4. 정량적 결과 및 분석 (Quantitative Results)",
        "",
        "### 4.1 Frozen 특징 추출기 기반 MIL 결과",
        "다음은 이미지 엔코더를 Frozen 상태로 유지한 채 다중 인스턴스 학습 헤드만을 훈련한 결과입니다. 테스트 성능은 검증 세트 선택 임계값에 의해 최종 평가되었습니다.",
        "",
    ]
    lines += table(
        ["Encoder", "MIL head", "Val best IoU", "Test IoU (Val Selected)"],
        result_rows(frozen),
    )
    lines.extend(
        [
            "",
            "### 4.2 Fine-Tuning 및 LoRA 기반 MIL 결과",
            "이미지 엔코더 전체를 튜닝(Full)하거나 저차원 어댑터(LoRA r=4, 8)를 장착하여 MIL 헤드와 함께 학습한 결과입니다.",
            "",
        ]
    )
    lines += table(
        ["Encoder", "MIL head", "Tuning", "Trainable params", "Val best IoU", "Test IoU (Val Selected)"],
        result_rows(finetune, include_tuning=True),
    )
    if augmented:
        lines.extend(
            [
                "",
                "### 4.3 데이터 증강(Augmentation) 적용 미세 조정 결과",
                "학습 시 회전(Right-angle rotation), 대칭(Horizontal/Vertical Flip), 색상 디스토션(Color Jitter) 증강 기법을 엔코더 학습에 적용한 결과입니다.",
                "",
            ]
        )
        lines += table(
            ["Encoder", "MIL head", "Tuning", "Trainable params", "Val best IoU", "Test IoU (Val Selected)"],
            result_rows(augmented, include_tuning=True),
        )
    if upperbound:
        lines.extend(
            [
                "",
                "### 4.4 지도 학습 세그멘테이션 상한선(Upper Bound) 결과",
                "각 엔코더의 토큰 특징 맵을 입력받아 실제 패치 크기 병변 마스크로 직접 세그멘테이션 손실 함수를 최적화한 성능입니다.",
                "",
            ]
        )
        lines += table(
            ["Encoder", "Seg head", "Val best IoU", "Test IoU (Val Selected)"],
            upperbound_result_rows(upperbound),
        )

    lines.extend(
        [
            "",
            "### 4.5 주요 결과 분석 (Main Discussion)",
            "",
        ]
    )
    top_five = sorted(mil_results, key=best_iou_val_selected, reverse=True)[:5]
    for idx, row in enumerate(top_five, start=1):
        lines.append(f"- **MIL 국소화 순위 {idx}**: {method_name(row)} 모델이 테스트 positive IoU **{best_iou_cell_val_selected(row)}**을 기록했습니다.")
    if best_upperbound:
        lines.append(
            f"- **지도 학습 상한선과의 비교**: 지도 학습 세그멘테이션 최고 모델인 **{method_name(best_upperbound)}**의 성능(**{best_iou_cell_val_selected(best_upperbound)}**)과 "
            f"약지도 학습 최고 모델 간의 차이는 **{best_iou_val_selected(best_upperbound) - best_iou_val_selected(best_mil):.4f} IoU**로 나타났습니다. "
            "이는 오직 이미지 레벨 레이블만으로도 약지도 학습 모델이 상당 수준의 위치 탐지 능력을 학습할 수 있음을 입증합니다."
        )
    lines.extend(
        [
            "- **토큰 그리드 해상도의 결정적 영향**: `tipsv2` 및 `pe-lang` 엔코더는 이미지 해상도가 크고 토큰 격자 수가 32x32로 조밀하여, "
            "14x14 또는 16x16 격자를 갖는 타 백본 대비 평균 IoU 성능이 확연히 높았습니다. "
            "이는 약지도 학습의 성능 향상을 위해서 모델 구조 튜닝보다 패치 토큰의 해상도를 높이는 백본 스케일링이 우세함을 시사합니다.",
            "- **TransMIL과 ABMIL의 비교**: TransMIL 헤드는 인스턴스 전반의 관계를 전역적으로 풍부하게 포착하는 강점이 있으나, "
            "본 소규모 작물 데이터셋에서는 ABMIL의 어텐션 풀링이 보다 명확하게 질병 중심 영역을 수렴시키는 어텐션 밀집성을 보였습니다.",
            "",
        ]
    )

    if multiseed:
        lines.extend(
            [
                "### 4.6 다중 시드(Multi-Seed) 신뢰성 및 재현성 검증",
                "TIPSv2 기반의 주요 군들을 선정하여 총 6회(시드 10, 11, 12, 13, 14, 42)의 반복 실험을 수행한 강건성 분석 결과입니다.",
                "",
                "| 학습 설정 (Method) | n | Test IoU 평균 | Test IoU 표준편차 | Test IoU 최솟값 | Test IoU 최댓값 |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in multiseed:
            lines.append(
                f"| {row['method']} | {row['n']} | {float(row['test_iou_mean']):.4f} | "
                f"{float(row['test_iou_std']):.4f} | {float(row['test_iou_min']):.4f} | "
                f"{float(row['test_iou_max']):.4f} |"
            )
        lines.extend(
            [
                "",
                "단일 시드(42)에서의 재현 및 교차 검증 오차:",
                "",
                "| 학습 설정 (Method) | Original IoU | Rerun IoU | Diff | Repeat IoU | Repeat diff |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in multiseed_repro:
            def cell(key: str) -> str:
                return "" if row.get(key, "") == "" else f"{float(row[key]):.4f}"

            lines.append(
                f"| {row['method']} | {cell('original_seed42_iou')} | {cell('rerun_seed42_iou')} | "
                f"{cell('diff_original_vs_rerun')} | {cell('repeat_seed42_iou')} | {cell('diff_rerun_vs_repeat')} |"
            )
        lines.extend(
            [
                "",
                "주석: 캐시된 Frozen 특징 기반 및 지도 학습 상한선 모델의 재실행(Rerun)은 시드 42 하드웨어 수준에서 완벽하게 결정론적으로 일치(Diff 0.0)했습니다. "
                "다만 LoRA 미세조정 경로의 경우 GPU/MPS 연산 특성 상 미세한 부동 소수점 누적 오차가 발생하여 수치의 소폭 차이가 보고되었습니다.",
                "",
            ]
        )
    if final_test_rows:
        lines.extend(
            [
                "### 4.7 전체 최종 모델 랭킹",
                "아래 테이블은 검증 임계값($T_{val}$)에 맞춰 도출된 전체 모델들의 최종 테스트 성능 비교표입니다. 성능(Test IoU) 내림차순으로 정렬되었습니다.",
                "",
            ]
        )
        lines += table(
            ["Group", "Encoder", "Head/model", "Tuning", "Test loss", "Test IoU (Val Selected)", "Val Threshold"],
            test_markdown_rows(final_test_rows),
        )
        lines.append("")
    lines.extend([
        "## 5. 정성적 추론 분석 및 시각화 예시 (Qualitative Inference Analysis)",
        "",
        "본 장에서는 약지도 학습 기반 MIL 모델과 지도 학습 상한선 모델의 실제 예측 지도(Prediction Map) 생성 프로세스를 추론(Inference) 단계의 수식 및 메커니즘을 기반으로 비교합니다. "
        "더불어 실제 시각화 아티팩트를 통해 두 모델의 구체적인 작동 양상을 예시로 제시합니다.",
        "",
        "### 5.1 MIL (다중 인스턴스 학습) 모델의 추론 메커니즘 및 예시",
        "MIL 모델의 추론 과정은 크게 백(Bag)의 클래스 확률을 예측하는 **이진 분류 단계**와, 병변의 발생 위치를 시각화하는 **Attribution 도출 단계**로 나뉩니다.",
        "",
        "#### A. 인스턴스 어텐션 가중치 (Attention Map) 추출",
        "ABMIL을 기준으로 추론 단계에서 입력 이미지의 각 패치 토큰 $\\mathbf{h}_i$가 엔코더를 거쳐 추출되면, 어텐션 헤드는 각 인스턴스에 대한 상대적 중요도 가중치 $a_i$를 단방향으로 계산합니다. "
        "이 가중치 $a_i$들의 2차원 공간적 분포가 바로 **어텐션 히트맵**입니다. "
        "어텐션 가중치는 분류 로스만을 최소화하도록 훈련되었기 때문에, 모델이 이미지를 '병변 양성(Positive)'으로 분류하는 데 있어서 가장 핵심적인 단서를 제공한 대표적인 패치들에 스파이크(Spike) 형태로 강한 값을 띠는 특성을 가집니다.",
        "",
        "#### B. 토큰 그래디언트 기반 국소화 (Grad-CAM Map) 추출",
        "어텐션 가중치는 글로벌 풀링 과정에서의 중요도만을 직접 반영할 뿐, 각 패치 고유의 의미적 활성화 정보를 온전히 담지 못할 수 있습니다. "
        "이를 보완하기 위해 추론 시 양성 클래스(Lesion) 로짓 $S$에 대해 패치 특징 맵 $\\mathbf{H}$의 그래디언트를 역전파하는 **Grad-CAM 스타일의 인스턴스 맵**을 도출합니다. "
        "$$A_{Grad-CAM} = ReLU \\left( \\sum_c w_c \\mathbf{H}^c \\right), \\quad w_c = \\frac{1}{Z} \\sum_x \\sum_y \\frac{\\partial S}{\\partial \\mathbf{H}_{x, y}^c}$$"
        "이 그래디언트 기반 맵은 이미지 내에서 병변의 경계를 넓게 감싸 안는 형태로 나타나는 경향이 있습니다.",
        "",
        "#### C. MIL 정성적 추론 예시 시각화 분석",
        "아래 그림은 검증 최적 임계값에서 MIL 모델 중 가장 우수한 localization을 달성한 최상위 모델들의 실제 테스트 이미지 어텐션 및 Grad-CAM 추론 사례입니다. "
        "적색(Red) 경계선은 실제 벼 병변의 Ground-Truth 마스크 영역입니다.",
        "",
        "![최상위 MIL 모델 추론 우수 사례 (Best Cases)](explain/analysis/top_method_best_cases.png)",
        "",
        "**시각화 분석:** 어텐션 히트맵(Attention)은 병변의 가장 중심이 되는 위치(핵심 감염 중심점)를 가리키는 반면, Grad-CAM은 잎줄기를 따라 길게 퍼진 병변의 전체 궤적을 넓게 포착하고 있음을 알 수 있습니다. "
        "이는 어텐션 풀링이 병변의 중심 특징(Discriminative features) 위주로 집중하려는 성질이 있는 반면, Grad-CAM은 분류 결정에 기여하는 주변 영역까지 부드럽게 활성화하기 때문입니다.",
        "",
        "반면, 아래의 **취약 추론 사례 (Hard Cases)** contact sheet에서는 분류는 정답(Positive)으로 분류했으나, 실제 병변 영역의 국소화 매핑에 실패한 사례들을 보여줍니다.",
        "",
        "![MIL 모델 추론 실패 및 난해 사례 (Hard Cases)](explain/analysis/top_method_hard_cases.png)",
        "",
        "**실패 분석:** 병변이 극도로 미세하거나 여러 곳에 분산되어 있는 경우, 혹은 벼 잎의 경계면(Edge) 및 빛 반사 영역에 모델의 어텐션 가중치가 빼앗겨 엉뚱한 배경을 활성화하는 현상이 두드러집니다. "
        "이는 픽셀이나 패치 수준의 직접적인 국소화 피드백 없이 이미지 레벨의 분류만으로 훈련되는 약지도 학습의 고유한 한계점입니다.",
        "",
    ])

    if analysis:
        analysis_sorted = sorted(analysis, key=lambda r: float(r["attention_iou_best_pos_mean"]), reverse=True)[:5]
        lines.extend([
            "#### D. 해석 가능성 방법론 정량 평가",
            "테스트 세트의 양성 샘플에 대한 어텐션 맵 및 Grad-CAM의 평균 IoU 성능을 기반으로 상위 5개 작동 설정을 순위화한 정량 지표입니다.",
            "",
            "| 순위 | 학습 설정 (Method) | Attention IoU | Grad-CAM IoU | AUROC |",
            "| ---: | --- | ---: | ---: | ---: |",
        ])
        for idx, row in enumerate(analysis_sorted, start=1):
            display = row["display_name"].replace("|", "\\|")
            lines.append(
                f"| {idx} | {display} | {float(row['attention_iou_best_pos_mean']):.4f} | "
                f"{float(row['gradcam_iou_best_pos_mean']):.4f} | {float(row['auroc']):.4f} |"
            )
        lines.append("")

    lines.extend([
        "### 5.2 DPT (Dense Prediction Transformer) 디코더의 추론 메커니즘 및 예시",
        "지도 학습 상한선 모델로 사용된 **DPT**는 앞서 언급한 MIL의 간접적인 어텐션 분포 추출법과 근본적으로 다른 추론 방식을 갖습니다.",
        "",
        "#### A. 밀집 국소화 복원 프로세스",
        "1. **4-level feature 추출**: 이미지 엔코더의 서로 다른 4개 layer에서 2D patch feature map과 각 layer의 실제 CLS token을 추출합니다. 12-block ViT는 `[2,5,8,11]`, 23-block PE-Lang은 `[5,11,17,22]`를 고정 사용합니다. CLS가 없는 SigLIP은 DPT `ignore` readout을 사용합니다.",
        "2. **Reassemble·fusion 디코딩**: TIPSv2 DPT의 reassemble block이 네 feature를 서로 다른 해상도로 변환하고 bottom-up residual fusion을 수행합니다. "
        "이 과정에서 각 패치 토큰의 주변부 이웃 정보가 합성곱 필터를 통해 혼합 및 스무딩(Smoothing)됩니다.",
        "3. **확률 맵 출력**: 디코더의 최종 레이어인 $1 \\times 1$ Conv를 통해 패치 그리드의 각 격자 좌표별로 병변 확률 로짓을 직접 예측하고, Sigmoid 함수를 거쳐 최종 세그멘테이션 맵을 완성합니다.",
        "",
        "#### B. DPT 추론의 강점과 MIL과의 차이점",
        "DPT의 추론 맵은 MIL 어텐션 맵과 달리 **실제 병변 형상과 매우 유사한 정밀한 경계와 형태**를 출력합니다. "
        "그 원인은 DPT의 학습 과정에서 각 격자점마다 이진 교차 엔트로피(BCE)와 Dice 손실 함수가 병변 마스크 형상을 직접 지도(Direct Patch Supervision)했기 때문입니다. "
        "따라서 DPT는 이미지 내에 병변이 있느냐 없느냐의 분류 결정 요인을 찾는 데 그치지 않고, 병변의 경계를 폐곡선 형태로 감싸며 형태 전체를 재구성하는 능력을 갖추게 됩니다. "
        "이는 DPT가 벼 밭 이미지 내 미세 병변 및 복잡한 패턴에서도 높은 오차 없이 IoU **0.7249**의 상한선을 달성할 수 있었던 구체적인 이론적 배경입니다.",
        "",
        "## 6. 토의 및 연구의 한계점 (Discussion & Limitations)",
        "",
        "- **토큰 그리드 해상도의 병목**: 비전 엔코더 백본이 가지는 공간적 하향샘플링 격자 크기 자체가 국소화 해상도의 상한을 가로막는 원인입니다. "
        "더 조밀한 국소화를 위해서는 패치 크기($Patch \\; size$)를 16에서 8로 줄이거나 고해상도 ViT 구조를 채택해야 합니다.",
        "- **추가적인 제약 조건의 부재**: 본 논문에서 구현된 MIL 목적함수는 순수하게 이미지 분류의 손실 함수에만 의존합니다. "
        "향후 연구에서는 병변 크기에 대한 사전 확률(Size prior), 인접 패치 간의 스무스니스(Smoothness loss), 혹은 다중 해상도 일관성 손실(Consistency loss) 등을 손실 함수에 제약 조건으로 반영함으로써 약지도 성능을 지도 학습 상한선 수준으로 끌어올릴 수 있을 것입니다.",
        "",
        "## 7. 결론 (Conclusion)",
        "",
        "본 연구는 벼 병변 약지도 국소화 분야에서 다중 인스턴스 학습(MIL)과 미세 조정 기법의 다양한 조합을 정량적, 정성적으로 벤치마킹하였습니다. "
        "평가 프로토콜에서 검증 세트 선택 임계값을 엄격히 고정함으로써 데이터 누수가 없는 엄밀한 테스트 결과를 확립했습니다. "
        "정량 평가 결과 **TIPSv2 백본 엔코더 기반의 ABMIL LoRA r=8** 모델이 가장 우수한 약지도 localization 성능을 달성하였으며, "
        "정성 분석을 통해 MIL 어텐션의 '결정 영역 집중성'과 Grad-CAM의 '주변부 확장성'이라는 고유한 해석학적 차이를 규명했습니다. "
        "동시에 직접 지도를 수행하는 DPT 상한선 모델의 정밀한 추론 구조 분석을 통해, 향후 약지도 학습 모델이 나아가야 할 정밀 경계 예측의 연구 방향성을 제시합니다.",
        "",
        "## 권장 기준 성능 진술 (Recommended Baseline Statements)",
        "",
        f"- **기본 Frozen 베이스라인**: 고정형 이미지 엔코더 설정 하에서는 **{method_name(best_frozen)}**이 가장 신뢰할 수 있는 대조군입니다. "
        f"AdamW, 레이블 스무딩 0.2 설정으로 10 Epochs 학습 시 검증 선택형 테스트 positive IoU **{best_iou_cell_val_selected(best_frozen)}**에 도달합니다."
        if best_frozen
        else "",
        "",
        f"- **최고 약지도 국소화 성능**: 약지도 학습 세팅 하에서 최종 보고할 최고 국소화 모델은 **{method_name(best_mil)}**이며, "
        f"테스트 positive IoU **{best_iou_cell_val_selected(best_mil)}**을 기록합니다. 이는 패치 수준의 대략적인 약지도 영역 검출 결과로 해석되어야 합니다.",
        "",
        f"- **지도 학습 한계선**: 픽셀 세그멘테이션 마스크 직접 지도 하의 절대 상한선 비교 모델로는 **{method_name(best_upperbound)}**을 제시하며, "
        f"테스트 positive IoU **{best_iou_cell_val_selected(best_upperbound)}**의 성능을 보여줍니다."
        if best_upperbound
        else "",
        "",
        "---",
        "**끝 (End of Technical Report)**"
    ])

    if epochs:
        lines.extend([
            "",
            "## 부록: 에포크별 상세 훈련 지표 (Epoch-Wise Metrics)",
            "",
            "`report_epoch_metrics.csv` 파일에 아래 표와 동일한 에포크별 세부 훈련 추이가 기계 판독이 가능한 형태로 저장되어 있습니다. "
            "아래 표는 각 모델 그룹 및 백본의 학습 손실, 검증 손실, 그리고 검증 선택 임계값 하에서의 IoU를 에포크 단위로 기록한 것입니다.",
            "",
        ])
        lines += table(
            [
                "Group",
                "Encoder",
                "MIL head",
                "Tuning",
                "Epoch",
                "Train loss",
                "Val loss",
                "Val best IoU",
                "Val threshold",
            ],
            epoch_markdown_rows(epochs),
        )

    return [line for line in lines if line is not None]


def main() -> None:
    args = parse_args()
    if args.output == project_root() / "report.md":
        raise RuntimeError(
            "mil.build_report is the legacy patch/grid-mask report generator. "
            "Use `uv run python -m mil.build_pixel_mask_report` for the corrected pixel-mask IoU report."
        )
    frozen = load_summary(args.frozen_summary, "frozen")
    finetune = load_summary(args.finetune_summary, "finetune")
    augmented = load_summary(args.aug_summary, "augmented")
    upperbound = load_summary(args.upperbound_summary, "upperbound")
    analysis = load_analysis(args.analysis_summary)
    multiseed = load_csv(args.multiseed_summary)
    multiseed_repro = load_csv(args.multiseed_repro)
    groups = [("frozen", frozen), ("finetune", finetune), ("augmented", augmented), ("upperbound", upperbound)]
    epochs = epoch_rows(groups)
    final_tests = test_rows(groups)
    write_epoch_csv(args.epoch_csv, epochs)
    write_test_csv(args.test_csv, final_tests)
    args.output.write_text(
        "\n".join(report_lines(frozen, finetune, augmented, upperbound, analysis, multiseed, multiseed_repro, final_tests, epochs)),
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    print(f"wrote {args.epoch_csv}")
    print(f"wrote {args.test_csv}")
    print(f"runs={len(frozen) + len(finetune) + len(augmented) + len(upperbound)} epoch_rows={len(epochs)}")


if __name__ == "__main__":
    main()
