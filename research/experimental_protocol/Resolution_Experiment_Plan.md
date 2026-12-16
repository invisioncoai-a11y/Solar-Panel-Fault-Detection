# Resolution & Upsampling Experiment Plan (`E6` and `E7`)

**Phase:** Phase 3 Specification (Executed in Phase 8)

---

## 1. Scientific Question
Original modules are `24 x 40` pixels (`40` height x `24` width, aspect ratio `5:3 = 1.667`). Transfer learning papers routinely upsample by **~52x pixel count** (`960 -> 50,176` pixels at `224x224`) using bilinear/bicubic square warping that distorts the `5:3` geometry. Experiments `E6` and `E7` disentangle **native spatial scale**, **upsampling interpolation**, **aspect-ratio preservation**, and **ImageNet pretraining**.

---

## 2. Controlled Experimental Matrix (`clean_19972`, Weighted CE, Same Val Early-Stop)

| Run ID | Model Architecture | Input Geometry | Aspect Ratio Preserved? | Pretrained Init | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`RES-1`** | `PVNativeCNN` (`~0.3M`) | `(1, 40, 24)` Native | **Yes (`5:3`)** | Scratch | Pure native `40x24` baseline (`E6`). |
| **`RES-2`** | `PVNativeCBAMCNN` (Optional) | `(1, 40, 24)` Native | **Yes (`5:3`)** | Scratch | Tests spatial+channel attention at native `40x24` (`E6`). |
| **`RES-3`** | `ResNet-18` (Scratch Control) | `(3, 224, 224)` Bicubic Warp | No (`1:1`) | **Scratch** | Isolates whether `224x224` capacity alone helps without ImageNet weights (`E7`). |
| **`RES-4`** | `ResNet-18` (Standard Warp) | `(3, 224, 224)` Bicubic Warp | No (`1:1`) | **ImageNet-1K** | Direct controlled counterpart to `Azimidokht 2026` / `Qader 2025` ResNet baselines (`E7`). |
| **`RES-5`** | `ResNet-18` (Aspect-Preserving Pad) | `(3, 224, 136)` -> Edge/Zero Pad `(3, 224, 224)` | **Yes (`5:3`)** | **ImageNet-1K** | Isolates aspect-ratio distortion effect on `Diode` vs `Cracking` (`E7`). |
| **`RES-6`** | `MobileNetV3-Small` / `EfficientNet-B0` (Optional) | `(3, 224, 224)` or Padded | Configurable | **ImageNet-1K** | Lightweight UAV deployment Pareto check (`E7`). |
| **`RES-7`** | `SolarAttnNet_Approx` (Optional Note) | `(3, 224, 224)` | No (`1:1`) | Scratch | Paper-inspired comparator explicitly tagged approximate due to paper contradictions (`E7`). |

---

## 3. Efficiency & Geometry Cost Metrics
Alongside Test `Macro-F1` and `Balanced Accuracy`, every arm records:
- Total & Trainable Parameters (`M`).
- Forward MACs / FLOPs per image.
- Single-image (`batch=1`) and batched (`batch=64`) CPU/GPU inference latency (`ms/img`) including CPU resize preprocessing overhead! (Crucial fairness control omitted in most prior transfer papers.)
