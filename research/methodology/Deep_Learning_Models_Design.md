# Deep Learning Models Design

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Research Methodology, Experimental Protocol, and Layered Software Architecture Design  
**Status:** Design Specification Only (No models trained or weights downloaded in Phase 3)

---

## 1. Architectural Strategy for `24x40` (`H=40, W=24`) Infrared Imagery

Literature review (Phase 2) showed two extremes: heavy `224x224` ImageNet backbones applied blindly via bilinear stretching, and compact native CNNs lacking fair cross-paradigm controls. Our design spans **four strictly controlled model families** trained on the identical `clean_19972` `70/15/15` split using the same PyTorch training engine (`Training_Core`).

---

## 2. Mandatory Model Families

### Family A (Mandatory): Native-Resolution Compact CNN (`DL-A: PVNativeCNN`)
- **Input Tensor:** `(B, 1, 40, 24)` — **zero spatial upsampling**, preserving exact pixel geometry and thermal gradients.
- **Architecture Design (`~0.18M–0.35M` parameters):**
  - Stem: `Conv2d(1 -> 32, k=3, padding=1) + BatchNorm2d + GELU/ReLU` -> `(32, 40, 24)`
  - Stage 1: `2x [Conv2d(32->32, 3x3, pad=1) + BN + ReLU]` + `MaxPool2d(2)` -> `(32, 20, 12)`
  - Stage 2: `Residual/ConvBlock(32 -> 64, 3x3)` + `MaxPool2d(2)` -> `(64, 10, 6)`
  - Stage 3: `Residual/ConvBlock(64 -> 128, 3x3)` + `MaxPool2d(2)` -> `(128, 5, 3)`
  - Stage 4: `ConvBlock(128 -> 192, 3x3)` -> `(192, 5, 3)`
  - Head: `AdaptiveAvgPool2d(1)` (or concatenated `AvgPool + MaxPool` preserving sparse `Hot-Spot` signal) -> `Dropout(0.3)` -> `Linear(192*2, 128)` -> `ReLU` -> `Linear(128, num_classes)`.
- **Scientific Purpose:** Directly tests whether domain-matched native `1x40x24` convolutional inductive bias matches or outperforms `11M–25M` parameter upsampled transfer backbones on Macro-F1 and inference latency.

### Family B (Mandatory): Upsampled Transfer Learning Backbone (`DL-B: ResNet-18`)
- **Primary Architecture:** `torchvision.models.resnet18` (`~11.2M` parameters), pre-trained on ImageNet-1K (`IMAGENET1K_V1` downloaded only when explicitly approved in Phase 8+).
- **Controlled Variants (to isolate geometry vs. pretraining effects):**
  1. **Standard Transfer Baseline (`DL-B1`):** `40x24 -> 224x224` bicubic warp, 3-channel gray repeat + ImageNet mean/std normalization, replacing `fc` with `(Dropout(0.3), Linear(512, num_classes))`. Mirrors standard benchmark practice (`Azimidokht et al. 2026`, `Korkmaz & Acikgoz 2022`).
  2. **Aspect-Preserving Padded Transfer (`DL-B2`):** Resize `40x24 -> 224x136` (preserving `5:3` PV aspect ratio) + symmetric zero/border pad to `224x224`. Tests whether square distortion harms rectangular `Diode` recognition.
  3. **Single-Channel Adapted Conv1 (`DL-B3`, optional ablation):** Sum/average pretrained RGB `conv1` weights along channel axis for `(B, 1, 224, 224)` input without artificial 3x RGB duplication.
- **Fine-Tuning Protocol:** Warmup head (`3–5` epochs with frozen backbone or differential LR `0.1x` backbone / `1.0x` head) followed by full-network AdamW fine-tuning with CosineAnnealingLR and Validation-Macro-F1 early stopping.

---

## 3. Optional / Benchmark-Comparison Families (`DL-C` to `DL-E`)

### Family C (Optional Lightweight Transfer): `MobileNetV3-Small/Large` or `EfficientNet-B0`
- Mirrors efficient mobile UAV deployment benchmarks (`Rahman et al. 2026`, `EfficientNet-B0` baselines in `Qader & Albalooshi 2025`), testing parameter-accuracy Pareto efficiency (`~2.5M–5.3M` params vs `ResNet-18` `11.2M` vs `PVNativeCNN` `~0.3M`).

### Family D (Optional Paper-Inspired Comparison): Approximate `SolarAttnNet` & `SlantNet` Notes
- **Strict Reproducibility Disclosure (from our Phase 3 Verbatim Audit of Qader & Albalooshi 2025):**
  - Because `SolarAttnNet` lacks source code, exhibits an unresolved parameter/FLOP discrepancy (`~0.44M` prose+Fig. 1 blocks vs `12.3M / 4.2G` in Table 7), and contradicts itself on Spatial Attention (`1x1` Fig. 1 vs `7x7` Eq. 2) and Head (`FC(128)` Fig. 1 vs omitted Sec. 3.1.5), **any implementation in our repo MUST be labeled `SolarAttnNet_Approx (Paper-Inspired)`**, explicitly never claiming exact reproduction of their `92.1%` Acc / `91.5%` F1.
  - Similarly, `SlantNet` (`Ayunts et al. 2025`) serves as a lightweight native-resolution literature comparator (`~88.5%` multiclass Acc reported) if implemented under our identical `clean_19972` split.

### Family E (Optional Native Attention CNN): `PVNativeCBAMCNN`
- Adds lightweight Channel + Spatial Attention (CBAM, `r=8`, `k=7`) directly at native `40x24` resolution (`DL-A + Attention`) without `224x224` upsampling, isolating whether spatial/channel attention genuinely benefits `40x24` PV thermal maps when confounded variables (`224x224` resize, random split leakage) are held constant.

---

## 4. Shared PyTorch Training & Imbalance Policy (`Training_Core`)

1. **Optimizer & Schedule:** `AdamW(lr=1e-3, weight_decay=1e-4)` for scratch native CNNs (`max_epochs=60`, patience `12` on `val_macro_f1`); `AdamW(lr=3e-4, weight_decay=1e-4)` for ImageNet transfer backbones (`max_epochs=40`, patience `10`).
2. **Augmentation Discipline (Train Split Only):**
   - Horizontal flip ($p=0.5$), vertical flip ($p=0.5$): **Physically valid** because PV module thermal orientation relative to top-down UAV camera is rotationally symmetric up to $180^\circ$!
   - **Prohibited / Excluded Augmentations:** Arbitrary $90^\circ$ aspect-swapping rotations (without handling `40x24 -> 24x40`), color jitter (non-radiometric grayscale), Mixup/CutMix in primary baselines (breaks discrete `Hot-Spot` vs `Diode` physical fault semantics). Small Gaussian noise ($\sigma=0.01$) tested only in controlled augmentation ablation.
3. **Loss Functions (Experiment `E5` Imbalance Ablation):**
   - `CE`: Standard unweighted Cross-Entropy.
   - `WCE`: Inverse-frequency class-weighted Cross-Entropy ($w_c \propto N / (K N_c)$, computed strictly from `train` counts).
   - `Focal`: Class-balanced Focal Loss ($\gamma = 2.0$) targeting hard minority faults (`Diode-Multi`, `Soiling`, `Hot-Spot-Multi`).
4. **Telemetry Logged Per Run:** Exact trainable parameter count, theoretical MACs/FLOPs (via `thop`/`fvcore` or analytical counter), peak GPU/RAM memory, epoch train/val loss & Macro-F1 curves, total wall-clock training time, and batch-1 + batch-64 inference latency (ms/image).
