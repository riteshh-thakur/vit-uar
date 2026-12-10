# ViT-Depth: monocular metric depth with the ViT-UAR backbone

ViT-Depth keeps the ViT-UAR backbone exactly as for detection and segmentation and adds only a light DPT-style head.
It is trained and tested on FLSea-VI with the split of the target paper, **UW-Depth** (Ebner et al., ICRA 2024).

## Results (FLSea-VI test sites u_canyon + sub_pier, 3,986 images)

Best-validation checkpoint (epoch 19 of 25), full ground-truth resolution, no test-time augmentation, one training run.
UW-Depth: published Table I, RGB only.

| Range | Model | RMSE (m) | RMSE log | SILog | MARE |
|---|---|---:|---:|---:|---:|
| full | UW-Depth | 0.596 | 0.171 | 0.127 | 0.137 |
| full | **ViT-Depth** | 0.625 | 0.169 | 0.123 | 0.136 |
| < 5 m | UW-Depth | 0.390 | 0.157 | 0.102 | 0.134 |
| < 5 m | **ViT-Depth** | 0.401 | 0.153 | 0.102 | 0.131 |
| < 1 m | UW-Depth | 0.263 | 0.254 | 0.049 | 0.281 |
| < 1 m | **ViT-Depth** | 0.206 | 0.197 | 0.046 | 0.217 |

The full analysis and all other metrics are in [WRITEUP.md](WRITEUP.md).

## Model

| Part | Design | Parameters |
|---|---|---:|
| Backbone | ViT-UAR-T: DeiT-T init; global attention in all 12 blocks with SRA 2×2 in blocks 2/5/8/11; DAM with A2 rank-32 `fc1`; VDCF interactions. Outputs F1–F4 at strides 4/8/16/32 (192 channels). | 10.07M (8.96M after A1) |
| Head | DPT fusion decoder: 1×1 projections to 128 channels, four fusion blocks with residual conv units (coarse to fine), then 3×3 conv → ×2 upsample → 3×3 conv → ReLU → 1×1 conv → `20 m × sigmoid`. | 2.32M |
| **Total** | | **12.39M as trained, 11.29M after export** (UW-Depth: 15.6M) |

DPT's "reassemble" stage is not needed because ViT-UAR already outputs spatial multi-scale maps.

## Training recipe ([configs/vit_depth_tiny_flsea.py](configs/vit_depth_tiny_flsea.py))

| Setting | Value | Reason |
|---|---|---|
| Input | 384 × 608 | FLSea's 1.59 aspect ratio, divisible by 32; 912 tokens keep global attention cheap |
| Loss | SILog, α = 10, λ = 0.85, valid pixels only | standard for metric depth (BTS, AdaBins, UW-Depth) |
| Optimiser | AdamW lr 1e-4, wd 0.05, layer decay 0.9, head lr × 10 | ViT-UAR recipe; the new head learns faster |
| Schedule | 25 epochs, batch 8, 500-iteration warm-up, poly decay | about 48k iterations |
| Precision | fp16 mixed precision | backbone attention and stride-4 path computed in fp32 where needed |
| Augmentation | horizontal flip; brightness / contrast / gamma equal on all channels; per-channel gain ±5 % | underwater colour (red attenuation) is a depth cue, so channel ratios are preserved; no hue / saturation jitter |
| Model selection | best validation AbsRel; validation = last 5 % of each training site | the test sites are only used once, at the end |

## Dataset: FLSea-VI

| Item | Value |
|---|---|
| Source | <https://www.kaggle.com/datasets/viseaonlab/flsea-vi> (Randall & Treibitz; licence CC BY-NC-SA 4.0) |
| Used | raw images + photogrammetry depth (no SeaErra-enhanced images), 968 × 608, 20,493 pairs from 12 sites |
| Split | test: u_canyon + sub_pier (3,986, as in UW-Depth); train: other 10 sites (15,481); val: last 5 % of each training site (826) |
| Storage | about 23 GB: lossless RGB PNG + depth as 16-bit PNG in millimetres (0 = no ground truth) |

Download and convert (streams only the needed files from the 90 GB Kaggle zip; rerun to resume):

```bash
python depth/tools/prepare_flsea.py datasets/FLSea-VI --workers 16
```

## Metrics

| Group | Metrics |
|---|---|
| UW-Depth (target paper) | RMSE (m), RMSE log, SILog, MARE (= AbsRel); full range, < 5 m, < 1 m (and < 10 m) |
| Standard | SqRel, log10, δ1, δ2, δ3 |
| Ours: scale | scale error \|log(median pred / median gt)\| |
| Ours: structure | AbsRel, RMSE, δ1 after median scaling (scale removed; also the self-supervised protocol, e.g. WaterMono) |
| Ours: boundaries | AbsRel and RMSE near ground-truth depth discontinuities (jump > 5 % between neighbours, ±2 px) |
| Ours: distance | AbsRel, RMSE, δ1 per distance band: 0–1, 1–2, 2–5, 5–10, 10–20 m |
| Ours: sites | all main metrics per test site (u_canyon, sub_pier) |
| Efficiency | parameters, GMACs, FPS and peak memory (`tools/benchmark.py`) |

Metrics are computed per image on valid pixels and averaged, except the distance bands, which pool pixels over all images.
Predictions are compared at the full ground-truth resolution, and also at UW-Depth's 240 × 320.

## Targets (UW-Depth, Table I, RGB only)

| Range | RMSE (m) | RMSE log | SILog | MARE |
|---|---:|---:|---:|---:|
| full | 0.596 | 0.171 | 0.127 | 0.137 |
| < 5 m | 0.390 | 0.157 | 0.102 | 0.134 |
| < 1 m | 0.263 | 0.254 | 0.049 | 0.281 |

## Commands (run from `vit-uar/`)

```bash
# CPU checks (no GPU): model, loss, optimiser, metrics, export, data
CUDA_VISIBLE_DEVICES= python depth/tests/check_depth.py

# smoke run (500 iterations) and full training on GPU 2, in the background
GPU=2 SMOKE=1 ./depth/run_train.sh
GPU=2 ./depth/run_train.sh
# same-head baseline with the original ViT-UWA-T backbone
CONFIG=depth/configs/vit_uwa_tiny_depth_flsea.py GPU=2 ./depth/run_train.sh

# test a checkpoint (add --flip for test-time flipping, --eval-size 240 320 for UW-Depth's resolution)
python depth/tools/test.py depth/configs/vit_depth_tiny_flsea.py work_dirs/vit_depth_tiny_flsea/best.pth
# cost: parameters, GMACs, FPS, memory
python depth/tools/benchmark.py depth/configs/vit_depth_tiny_flsea.py
# deployable export (A1 merge, exact)
python depth/tools/export.py depth/configs/vit_depth_tiny_flsea.py work_dirs/vit_depth_tiny_flsea/best.pth work_dirs/vit_depth_tiny_flsea/export
# depth maps for your own images
python depth/tools/demo.py --config depth/configs/vit_depth_tiny_flsea.py --checkpoint work_dirs/vit_depth_tiny_flsea/best.pth --input images/
```

After training, `work_dirs/vit_depth_tiny_flsea/test_results.txt` holds every metric for both `best.pth` and
`last.pth`, at both resolutions, with the UW-Depth comparison.

## Files

| Path | Contents |
|---|---|
| `vitdepth/model.py` | ViT-Depth: ViT-UAR backbone + DPT head |
| `vitdepth/losses.py` | SILog and the optional log-depth gradient loss |
| `vitdepth/data.py` | FLSea-VI dataset and underwater-aware augmentation |
| `vitdepth/metrics.py` | all metrics |
| `vitdepth/optim.py` | layer-decay AdamW and the schedule |
| `vitdepth/engine.py` | evaluation, checkpoints, UW-Depth reference numbers |
| `tools/` | `prepare_flsea.py`, `train.py`, `test.py`, `benchmark.py`, `export.py`, `demo.py` |
| `configs/` | ViT-Depth (`vit_depth_tiny_flsea.py`) and the same-head ViT-UWA-T baseline |
