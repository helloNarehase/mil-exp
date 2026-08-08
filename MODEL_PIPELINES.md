# MIL 모델 조합과 학습 파이프라인

이 문서는 현재 실험 코드에 있는 모든 조합을 하나의 구조로 정리한다. 실험의 핵심 축은 `backbone × regime × head × objective × seed`이다. 백본마다 공식 입력 크기와 patch grid는 다르지만, 데이터 split·mini-batch·effective batch·seed 정책·auxiliary loss weight는 공통으로 고정한다. Regime별 optimizer 설정 차이는 아래에 별도로 명시한다.

## 1. 전체 실험 구조

```mermaid
flowchart LR
    I["입력 이미지"] --> P["백본별 공식 resize·normalize"]
    P --> B{"7개 pretrained backbone"}

    B --> FZ["Frozen Cached"]
    B --> L4["LoRA rank 4"]
    B --> L8["LoRA rank 8"]
    B --> UBF["Upperbound: frozen feature"]
    B --> UBL["Upperbound: LoRA4 / LoRA8"]

    FZ --> T["Patch-token bag"]
    L4 --> T
    L8 --> T
    T --> A["ABMIL"]
    T --> M["TransMIL"]

    A --> O{"Objective"}
    M --> O
    O --> CE["none: bag CE"]
    O --> NS["nce: seeded random batch"]
    O --> NB["nce_balanced: 4 negative + 4 positive"]
    O --> LJ["lejepa: SIGReg regularizer"]

    UBF --> PS["PatchSeg"]
    UBF --> DPT["DPT-style decoder"]
    UBL --> PS
    UBL --> DPT
    PS --> DL["Dense-mask BCE + Dice"]
    DPT --> DL

    CE --> R["Bag class + localization map"]
    NS --> R
    NB --> R
    LJ --> R
    DL --> S["Dense segmentation map"]
```

기본 grid는 다음과 같다.

- Backbone: `eupe_vitb16`, `dinov3`, `tipsv2`, `pe-core`, `pe-lang`, `clip`, `siglip`
- Weak-MIL head: `abmil`, `transmil`
- Weak-MIL regime: `fz`, `lora4`, `lora8`
- Weak-MIL objective: `none`, `nce`, `nce_balanced`, `lejepa`
- Upperbound head: `patchseg`, `dpt` (각각 frozen, LoRA4, LoRA8)
- Frozen/Upperbound-Frozen seed: `42`, `24`, `12`
- LoRA/Upperbound-LoRA seed: 대표 seed `42` 하나
- Dataset split seed: 항상 `1234`
- Mini-batch / effective batch: 항상 `8 / 8`

LoRA 계열은 계산 비용을 통제하기 위해 `run_exp.sh`와 LoRA runner에 명시된 대표 seed `42` 하나만 사용한다. 이 규칙은 공유 default env의 복수 seed 설정이 아니라 `LORA_SEED` 정책이다. `online-frozen`은 구현되어 있지만 기본적으로 꺼져 있다. 모든 epoch는 base encoder를 제외한 adapter-only checkpoint로 저장한다.

### 공통 조립 구조

```mermaid
flowchart LR
    TR["Trainer(seed, optimizer, task)"] --> EN{"Encoder factory"}
    TR --> HD{"Head factory"}
    TR --> PJ{"Optional Projector factory"}
    EN --> F["FrozenEncoder cached / online"]
    EN --> L["LoRAEncoder r=4 / r=8"]
    HD --> A["ABMIL"]
    HD --> T["TransMIL"]
    HD --> P["PatchSeg"]
    HD --> D["DPTHead"]
    PJ --> N["Projector nce"]
    PJ --> J["Projector lejepa"]
```

실제 CLI는 모두 `Trainer(encoder_factory, head_factory, projector_factory, seed=...)`로 수렴한다. Factory는 `Trainer` 내부에서 seed를 적용한 뒤 호출되므로, 객체를 먼저 만들어 전달하는 API는 허용하지 않는다. `Projector("nce")`와 `Projector("lejepa")`는 ABMIL/TransMIL에만 연결되며, dense-mask head에 projector를 전달하면 즉시 오류로 처리한다.

| 파일 | 책임 |
|---|---|
| `mil/encoder_adapters.py` | `FrozenEncoder`, `LoRAEncoder`, encoder output 표준화 |
| `mil/heads.py` | `ABMIL`, `TransMIL`, `PatchSeg`, `DPTHead` |
| `mil/projectors.py` | NCE/LeJEPA projector와 규제 loss |
| `mil/tasks.py` | MIL CE 또는 dense BCE+Dice 학습·평가 규칙 |
| `mil/trainer.py` | 조립, optimizer, epoch loop, validation 선택 |
| `mil/checkpoints.py` | epoch별 adapter-only 저장·로드 |

## 2. Backbone과 patch-token bag

| Backbone | Model | Input | Patch | Token grid | Token count | Feature dim |
|---|---|---:|---:|---:|---:|---:|
| EUPE | `eupe_vitb16` | 256×256 | 16 | 16×16 | 256 | 768 |
| DINOv3 | `vit_base_patch16_dinov3.lvd1689m` | 256×256 | 16 | 16×16 | 256 | 768 |
| TIPSv2 | `tips_v2_oss_b14` | 448×448 | 14 | 32×32 | 1,024 | 768 |
| PE-Core | `vit_pe_core_base_patch16_224.fb` | 224×224 | 16 | 14×14 | 196 | 768 |
| PE-Lang | `vit_pe_lang_large_patch14_448.fb` | 448×448 | 14 | 32×32 | 1,024 | 1,024 |
| CLIP | `vit_base_patch16_clip_224.openai` | 224×224 | 16 | 14×14 | 196 | 768 |
| SigLIP | `vit_base_patch16_siglip_224.v2_webli` | 224×224 | 16 | 14×14 | 196 | 768 |

이미지를 각 backbone의 공식 입력 크기로 변환한 뒤, CLS token이 아닌 patch token 집합

\[
H = \{h_1, h_2, \ldots, h_N\}, \quad h_i \in \mathbb{R}^{D}
\]

을 MIL의 bag으로 사용한다. 입력 크기와 token 수는 backbone 공식 사양이므로 강제로 통일하지 않는다. 대신 NCE의 negative token 수를 활성 batch당 128개로 고정해 token-grid 크기가 contrastive denominator를 직접 바꾸지 않게 한다.

## 3. Backbone 학습 regime

```mermaid
flowchart TB
    X["이미지"] --> E["Pretrained encoder"]
    E --> H["Patch tokens"]

    subgraph F["Frozen Cached"]
        FC["Encoder requires_grad = false"] --> C["Feature cache .pt"]
        C --> FH["MIL head only trainable"]
    end

    subgraph L["LoRA"]
        LF["Original Linear weight frozen"] --> LA["Low-rank A"]
        LA --> LB["Low-rank B"]
        LB --> SUM["W x + alpha/r B A x"]
        SUM --> LH["LoRA parameters + MIL head trainable"]
    end

    H --> FC
    H --> LF
```

### Frozen Cached

Encoder를 eval/frozen 상태로 두고 patch token을 한 번 추출해 cache한다. 이후의 모든 seed·head·objective 실험은 같은 feature cache를 읽고 MIL head만 학습한다. 가장 빠르고, backbone adaptation은 없다.

### LoRA rank 4 / rank 8

Encoder 내부의 `nn.Linear`을 재귀적으로 LoRA linear로 교체한다. 기존 weight와 bias는 고정하고 low-rank `A`, `B` 및 MIL head만 학습한다.

\[
y = Wx + \frac{\alpha}{r} B A x, \qquad \alpha=r
\]

현재 구현은 attention q/k/v만 선택하는 방식이 아니라 encoder 하위의 모든 linear layer를 대상으로 한다. 따라서 논문에서는 `LoRA on all encoder Linear modules`로 명시해야 한다.

### Online Frozen

Encoder를 고정한 채 매 mini-batch마다 이미지를 encoder에 통과시키는 비교용 경로다. Frozen Cached와 학습 가능 parameter는 같지만, online augmentation을 적용할 수 있고 매 epoch encoder forward가 반복된다. 현재 기본 설정은 `RUN_ONLINE_FROZEN=0`이다.

## 4. ABMIL head

```mermaid
flowchart LR
    T["Patch tokens N×D"] --> FP["Linear D→512 + ReLU"]
    FP --> V["tanh branch: 512→128"]
    FP --> U["sigmoid gate: 512→128"]
    V --> G["Element-wise product"]
    U --> G
    G --> W["Linear 128→1"]
    W --> SM["Softmax over patches"]
    SM --> A["Attention a_i"]
    A --> WS["Weighted sum of 512-d patch features"]
    FP --> WS
    WS --> C["Linear 512→2"]
    C --> Y["Bag logits"]
    A --> MAP["Localization map"]
```

ABMIL은 Ilse 등의 gated-attention 핵심 식을 patch-token bag에 적용한다.

\[
a_i = \operatorname{softmax}_i\left(w^\top
\left[\tanh(Vh_i) \odot \sigma(Uh_i)\right]\right)
\]

\[
z = \sum_i a_i h_i, \qquad \hat y = Cz
\]

Bag classification은 2-class cross entropy로 학습하고, attention \(a_i\)를 patch grid로 reshape한 뒤 localization map으로 사용한다. 원 구현의 핵심 attention 구조는 같지만 pretrained image patch-token 입력과 2-class CE에 맞게 적응된 구현이다.

## 5. TransMIL head

```mermaid
flowchart LR
    T["Patch tokens N×D"] --> P["Linear D→512 + ReLU"]
    P --> PAD["정사각 grid로 token padding"]
    PAD --> CLS["Learnable CLS token prepend"]
    CLS --> N1["Nyström self-attention layer 1"]
    N1 --> PE["PPEG: depth-wise 7×7 + 5×5 + 3×3"]
    PE --> N2["Nyström self-attention layer 2"]
    N2 --> LN["LayerNorm"]
    LN --> BC["CLS → Linear 512→2 → bag logits"]
    LN --> TC["Patch tokens → shared classifier positive logit"]
    TC --> SG["Sigmoid → localization map"]
```

Bag classification 경로는 TransMIL의 `Linear projection → CLS token → Nyström attention → PPEG → Nyström attention → CLS classifier` 구조를 따른다. PPEG는 3×3, 5×5, 7×7 depth-wise convolution으로 위치 정보를 주입한다.

단, 공식 TransMIL은 기본적으로 bag classification 모델이며 pixel/patch localization map을 정의하지 않는다. 현재 코드의 TransMIL localization은 최종 patch token에 bag classifier의 positive-class linear weight를 공유해 계산한 sigmoid score이다. 따라서 bag classification 경로는 TransMIL adaptation이지만, localization branch는 이 프로젝트에서 추가한 방식으로 명시해야 한다.

## 6. Objective는 어디에 붙는가

```mermaid
flowchart TB
    H["ABMIL or TransMIL"] --> BL["Bag logits"]
    H --> PF["Final patch features"]
    H --> AT["Patch attention / score"]

    BL --> CE["Bag cross entropy"]

    PF --> NCE["NCE"]
    AT --> NCE
    LAB["Bag labels"] --> NCE
    NCE --> SUM["Total loss"]
    CE --> SUM

    PF --> PROJ["Shared learned projector"]
    PROJ --> FLAT["Fixed tokens per bag, then flatten"]
    FLAT --> SIG["LeJEPA SIGReg: Epps–Pulley + random slicing"]
    SIG --> SUM
```

Objective는 backbone 앞이나 head 뒤에 별도의 모델로 붙는 것이 아니라, MIL head가 내보낸 bag logits·patch feature·attention에서 계산되는 학습 loss branch이다. 추론 모델 구조는 objective에 관계없이 같다.

### `none`: bag classification baseline

\[
\mathcal{L} = \mathcal{L}_{CE}(\hat y, y)
\]

이미지 단위 label만 사용하며 localization mask는 학습 loss에 들어가지 않는다.

### `nce`: seed-dependent random-batch NCE

다른 objective와 같이 train set 전체를 매 epoch 시드 기반으로 shuffle하고 replacement 없이 한 번씩 사용한다. Batch에 positive와 negative bag이 모두 있을 때만 NCE가 활성화되며, 그렇지 않은 batch에서는 NCE loss가 0이다. 따라서 seed에 따라 NCE 활성 비율이 달라질 수 있고 이 비율은 매 epoch JSON/history에 기록된다.

### `nce_balanced`: 4:4 balanced-batch NCE

모든 mini-batch를 negative 4개와 positive 4개로 구성하므로 NCE가 모든 batch에서 활성화된다. Train 128개, batch 8 기준으로 epoch당 16 update와 클래스별 64 draw를 사용한다. 원래 train 분포가 21 negative / 107 positive이므로 negative는 재표집되고 positive는 epoch당 부분 표본된다. 즉 이 버전은 NCE만이 아니라 CE가 보는 클래스 노출도 균등해지므로 별도 sampling ablation으로 보고해야 한다.

### 공통 attention-selected intra-bag InfoNCE 계산

1. MIL head의 512-dimensional patch feature를 학습 가능한 `Linear(512,512) → LayerNorm → GELU → Linear(512,128)` projection head에 통과시킨 뒤 L2 normalize한다.
2. Positive bag에서 attention 상위 10% patch를 선택한다. `topk` index 선택은 non-differentiable하므로 InfoNCE gradient가 attention score 자체로 직접 흐르지는 않는다.
3. 선택된 각 patch를 query로 사용하고, 같은 positive bag에서 선택된 다른 patch 하나를 positive key로 pair한다. Prototype이나 class mean은 사용하지 않는다.
4. Negative bag의 projected patch pool에서 정확히 128개를 seed-dependent random sampling해 negative key로 사용한다.
5. Positive key를 logit column 0에 두고 128개 negative key와 경쟁시키는 one-positive InfoNCE cross entropy를 temperature 0.07로 계산한다.

\[
q_i=g(h_i), \qquad k_i^+=g(h_{\pi(i)}), \qquad k_j^-=g(h_j^-)
\]

\[
\mathcal{L}_{InfoNCE}^{(i)} =
-\log
\frac{\exp(\operatorname{sim}(q_i,k_i^+)/\tau)}
{\exp(\operatorname{sim}(q_i,k_i^+)/\tau)+
\sum_{j=1}^{128}\exp(\operatorname{sim}(q_i,k_j^-)/\tau)}
\]

\[
\mathcal{L} = \mathcal{L}_{CE} + 0.1\mathcal{L}_{InfoNCE}
\]

이 loss의 softmax 구조는 표준 one-positive InfoNCE이다. InfoNCE의 필수 요소는 multi-view augmentation이 아니라 같은 underlying sample에서 유래한 query–positive key와 negative key의 정의이다. 여기서 underlying sample은 image/bag이며, \(q_i\)와 \(k_i^+\)는 같은 positive bag에서 attention으로 선택된 서로 다른 patch 표현이고, \(k_j^-\)는 negative bag patch 표현이다. Positive bag의 모든 patch가 실제 positive instance라는 보장은 없으므로 attention top-k가 pseudo-positive selector로 작동한다. 보고시 `supervised attention-selected intra-bag InfoNCE`라고 명명한다.

### `lejepa`: SIGReg regularization

MIL head의 최종 patch feature \([B,N,512]\)를 NCE와 같은 구조의 학습 가능한 projector에 통과시킨다. Bag마다 고정된 수의 token을 선택한 뒤 flatten하여 pinned `lejepa` package의 `EppsPulley`와 `SlicingUnivariateTest`를 적용한다. NCE는 projector 출력에 L2 normalization을 적용하고, SIGReg는 signed raw projection을 사용한다.

\[
\mathcal{L} = \mathcal{L}_{CE} + 0.1\mathcal{L}_{SIGReg}
\]

이 경로는 LeJEPA의 SIGReg component를 공식 패키지로 계산하지만, multi-view encoder·projector·invariance objective를 포함한 full LeJEPA training pipeline은 아니다. 따라서 결과 표에서는 `LeJEPA/SIGReg auxiliary regularization`으로 부르는 편이 정확하다.

## 7. Dense-mask Upperbound

```mermaid
flowchart LR
    I["입력 이미지"] --> RG{"백본 regime"}
    RG --> FE["Frozen: cached features"]
    RG --> LE["LoRA4/8: online encoder"]
    FE --> PT["Final patch tokens"]
    FE --> MS["4 normalized intermediate layers + actual CLS tokens"]
    LE --> PT
    LE --> MS
    PT --> PS["PatchSeg: MLP per token"]
    MS --> DP["TIPSv2 DPT reassemble + fusion decoder"]
    PS --> PM["Patch-grid mask logits"]
    DP --> PX["Input-resolution pixel logits"]
    GT["Dense ground-truth mask"] --> L["BCE + Dice"]
    PM --> L
    PX --> L
```

Upperbound는 image label만 사용하는 ABMIL/TransMIL과 달리 dense mask를 학습 target으로 사용한다. PatchSeg와 DPT 모두 frozen, LoRA4, LoRA8 backbone regime을 지원한다. 따라서 같은 head factor로 합쳐 비교하면 안 되며, 약지도 localization의 성능 상한 참고선으로 사용한다.

Frozen UB는 final token(PatchSeg) 또는 4개 intermediate(DPT)를 먼저 cache하고 head만 학습한다. UB-LoRA는 cache를 사용하지 않고 이미지를 encoder에 online으로 통과시켜 LoRA parameter와 dense head를 같이 학습한다. UB에는 NCE/LeJEPA projector를 붙이지 않는다.

- `PatchSeg`: 각 patch token에 `Linear → GELU → Linear(1)`을 적용해 patch-grid mask를 예측한다.
- `DPT`: TIPSv2 repository의 `SegmentationDecoder`를 사용한다. Backbone의 서로 다른 4개 normalized intermediate layer와 각 layer의 실제 CLS token을 캐시한다. 12-block ViT는 공식 ViT-B 설정 `[2,5,8,11]`, 23-block PE-Lang은 `[5,11,17,22]`를 고정 사용한다. CLS token이 없는 SigLIP은 가짜 token을 만들지 않고 공식 decoder의 `readout_type="ignore"`를 사용한다. 나머지 backbone은 `project` readout으로 실제 CLS를 합친다. Decoder의 reassemble channel은 embedding dimension에 맞춰 `(D/8,D/4,D/2,D)`로 설정하며, 네 scale을 bottom-up fusion한 뒤 입력 해상도 pixel logits를 생성한다.

\[
\mathcal{L}_{upper} = \mathcal{L}_{BCE}(M, M^*) + \mathcal{L}_{Dice}(M, M^*)
\]

기본 가중치는 `bce_weight=1.0`, `dice_weight=1.0`이다.

## 8. 학습·평가 흐름

```mermaid
flowchart LR
    S["Fixed split seed 1234"] --> TR["Train 60%"]
    S --> VA["Validation 20%"]
    S --> TE["Test 20%"]
    ES["Experiment seed 42 / 24 / 12"] --> TR
    TR --> E["50 epochs, batch 8, accumulation 1"]
    E --> BV{"Select best epoch"}
    BV --> WM["Weak MIL: minimum validation CE loss"]
    BV --> UB["Upperbound: maximum validation pixel IoU"]
    VA --> BV
    WM --> VT["Select threshold on validation"]
    UB --> VT
    VT --> FT["Apply fixed validation threshold to test"]
    TE --> FT
    FT --> J["Per-run metrics/history"]
    J --> PKG["experiment_results.json"]
```

Split membership은 학습 seed와 무관하게 seed 1234로 고정된다. Seed 42, 24, 12는 model initialization, train sampling order, optimization randomness, 그리고 augmentation을 켰 경우의 augmentation randomness에만 영향을 준다. 기본 LoRA runner는 train augmentation을 켜지 않는다. Validation과 test loader는 shuffle하지 않는다.

모든 regime의 실제 mini-batch와 effective batch는 8이며 gradient accumulation은 1이다. Weak-MIL checkpoint는 validation CE loss 최솟값으로, PatchSeg/DPT checkpoint는 validation positive-sample pixel IoU 최댓값으로 선택한다. 그 뒤 grid threshold와 pixel threshold를 validation에서 각각 선택하고 test에 고정 적용한다. 최종 primary endpoint는 validation-selected pixel threshold에서의 positive-sample test pixel IoU이다. Test 결과를 보고 checkpoint나 threshold를 다시 선택하지 않는다.

현재 optimizer 설정은 다음과 같다.

| Regime | Trainable parameters | Learning rate | Weight decay | CE label smoothing |
|---|---|---|---:|---:|
| Frozen Cached | MIL head | head `3e-4` | `1e-4` | `0.0` |
| LoRA r=4/r=8 | encoder LoRA + MIL head | LoRA `1e-4`, head `3e-4` | `1e-4` | `0.2` |
| Upperbound Frozen | PatchSeg/DPT head | head `3e-4` | `1e-4` | N/A |
| Upperbound LoRA r=4/r=8 | encoder LoRA + PatchSeg/DPT head | LoRA `1e-4`, head `3e-4` | `1e-4` | N/A |

즉 batch 크기와 auxiliary objective 설정은 맞춰져 있지만 Frozen Cached와 LoRA의 CE label smoothing은 현재 완전히 같지 않다. 순수한 backbone adaptation 효과만 주장하려면 이 차이를 통일하거나 ablation으로 보고해야 한다.

### 재현성과 저장 계약

- 각 Python process는 실험 seed와 같은 `PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, CPU math thread 1개로 시작한다.
- PyTorch deterministic algorithm을 `warn_only=False`로 강제하고 cuDNN benchmark와 TF32를 끈다.
- Train/validation/test DataLoader는 독립적인 seeded generator와 worker seed function을 사용한다.
- 완료 timing이 GPU 배정을 바꾸지 않도록 job identity의 stable hash로 물리 GPU를 결정한다. OOM retry는 더 큰 compatible GPU 집합에서 다시 결정한다.
- EUPE/TIPSv2 repository commit과 checkpoint SHA-256을 `setup_models.sh`에서 검증한다. TIPS repository 내의 공식 checkpoint와 runtime에 영향을 주지 않는 로컬 변경은 보존하되, `pytorch/` runtime source가 변경된 경우는 실험을 중단한다.
- 모든 epoch에 `epoch_NNN.adapter.pt`를 저장한다. Frozen은 head와 선택적 projector, LoRA는 LoRA A/B·head·선택적 projector, UB는 dense head와 해당하는 LoRA A/B만 포함하며 frozen base weight는 저장하지 않는다.
- `checkpoint_index.json`은 모든 epoch 파일과 validation 선택 기준, best epoch을 기록한다. Metrics에는 재현성 schema, Python/CUDA/cuDNN/PyTorch 정보, GPU 식별자와 공식 asset pin을 남긴다.

## 9. 결과를 비교하는 방법

공정한 비교 단위는 다음과 같다.

1. Frozen–LoRA 비교: backbone, MIL head, objective, seed를 모두 맞춘다.
2. ABMIL–TransMIL 비교: 같은 weak-MIL regime 안에서만 비교한다.
3. PatchSeg–DPT 비교: 같은 dense-mask Upperbound 안에서만 비교한다.
4. Weak-MIL–Upperbound 비교: 동일 supervision 비교가 아니라 image-label 학습과 dense-mask 상한의 격차로 해석한다.
5. `nce`–`nce_balanced` 비교: objective 수식은 같지만 batch sampling과 CE class exposure가 다른 sampling ablation으로 해석한다.
6. 최종 보고: Frozen/Upperbound-Frozen은 seed 42, 24, 12의 mean·sample SD·개별 run을 함께 제시한다. LoRA/Upperbound-LoRA는 seed 42 단일 run이므로 분산 추정 없이 개별 결과로 보고한다.

최종 `experiment_results.json`은 각 run의 전체 metrics·history·sampling metadata와 regime/backbone/head/objective별 분석을 하나의 패키지로 저장한다.
