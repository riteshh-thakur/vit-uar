# ViT-Depth: underwater monocular metric depth with the ViT-UAR backbone

*Write-up of the depth-estimation work, 9–10 December 2026.*

## 1. Summary

ViT-UAR is our common underwater backbone. It is already used for instance segmentation and detection (USIS10K) and
for semantic segmentation (SUIM). Here we test whether the **same backbone, with only a new head**, can also do
monocular metric depth estimation.

- **Model.** ViT-Depth is the ViT-UAR-T backbone, unchanged, plus a light DPT-style decoder: 12.39M parameters, or
  11.29M after the exact export merge.
- **Data and target.** FLSea-VI, the largest real underwater RGB-D dataset with metric ground truth. The target paper
  is **UW-Depth** (Ebner et al., ICRA 2024), which we compare against in its single-image (RGB-only) setting.
- **Protocol.** UW-Depth's split, its metrics and its depth ranges.

**Result.** Against UW-Depth's 12 published numbers, ViT-Depth is:

- **better on 9:** every metric below 1 m, and RMSE log and MARE at every range (also SILog over the full range);
- **tied on 1:** SILog below 5 m;
- **slightly worse on 2:** absolute RMSE, by 4.9 % over the full range and 2.8 % below 5 m.

It uses **21 % fewer parameters** (12.39M vs 15.6M). The training run took 9.6 hours on one shared A40.

| Range | Metric | **ViT-Depth (ours)** | UW-Depth (RGB only) | Result |
|---|---|---:|---:|---|
| Full | RMSE (m) ↓ | 0.625 | **0.596** | 4.9 % worse |
| Full | RMSE log ↓ | **0.169** | 0.171 | better |
| Full | SILog ↓ | **0.123** | 0.127 | better |
| Full | MARE (AbsRel) ↓ | **0.136** | 0.137 | better |
| < 5 m | RMSE (m) ↓ | 0.401 | **0.390** | 2.8 % worse |
| < 5 m | RMSE log ↓ | **0.153** | 0.157 | better |
| < 5 m | SILog ↓ | 0.102 | 0.102 | tie |
| < 5 m | MARE ↓ | **0.131** | 0.134 | better |
| < 1 m | RMSE (m) ↓ | **0.206** | 0.263 | 22 % better |
| < 1 m | RMSE log ↓ | **0.197** | 0.254 | 22 % better |
| < 1 m | SILog ↓ | **0.046** | 0.049 | better |
| < 1 m | MARE ↓ | **0.217** | 0.281 | 23 % better |
| – | Parameters | **12.39M** | 15.6M | 21 % fewer |

*Ours: best-validation checkpoint (epoch 19 of 25), 3,986 test images, evaluated at full ground-truth resolution
(608 × 968), no test-time augmentation. UW-Depth: Table I of their paper, the "0 priors" rows.*

## 2. Why depth, and why this target

**One backbone for many tasks.** The goal of ViT-UAR is a single underwater backbone that serves several perception
tasks by changing only the head:

| Task | Head | Status |
|---|---|---|
| Instance segmentation / detection | Mask R-CNN | done |
| Semantic segmentation | UperNet | done |
| Monocular depth | DPT | this work |

Depth gives distance to obstacles, which perception-based navigation needs on top of detection and segmentation.

**Why UW-Depth is the right target paper:**

- It is supervised and predicts metric depth, the same setting as ours. Self-supervised methods are evaluated with
  median scaling, so their numbers are not comparable with metric results.
- It is trained and tested on FLSea, with a fixed, reproducible split: two whole sites are held out for testing.
- It reports a single-image (RGB-only) result ("0 priors"), which is our setting. Its main method also uses about 200
  sparse depth points per image from SLAM; we compare only against the version without them.
- Its code is public, so it can be retrained on our split later.

**Alternatives rejected:**

- **WaterMono** (IEEE TIM 2025) is self-supervised and evaluated with median scaling. Its split also takes test frames
  from the same scenes as training.
- **Cai & Metzler (2025)** evaluates models that never saw FLSea during training, so beating them after training on
  FLSea would prove little.

## 3. Dataset: FLSea-VI

| Item | Value |
|---|---|
| Source | Randall & Treibitz, *FLSea: Underwater Visual-Inertial and Stereo-Vision Forward-Looking Datasets*; Kaggle `viseaonlab/flsea-vi` |
| Licence | CC BY-NC-SA 4.0 (research use) |
| Content | 12 sites: 4 in Mediterranean canyons, 8 in the Red Sea; forward-looking camera at 10 fps; shallow water (< 10 m) |
| Images | raw, unenhanced RGB, 968 × 608, 8-bit (the SeaErra-enhanced copies are not used, as in UW-Depth) |
| Ground truth | metric depth from offline photogrammetry (Agisoft Metashape); float metres; 0 where photogrammetry failed (moving fish, water, thin objects) |
| Pairs used | **20,493** (of 22,451 depth maps; 1,958 frames have no raw image) |
| Depth range | mostly 1–10 m, up to about 19 m |

**Split (UW-Depth's):**

| Split | Sites | Images |
|---|---|---:|
| Test | u_canyon (2,895) + sub_pier (1,091) | **3,986** |
| Train | the other 10 sites | **15,481** |
| Validation | last 5 % of each training site, in time order, after a 20-frame gap dropped from training | **826** |

The test sites are used only once, for the final evaluation; model selection uses the validation split.

**How the data was obtained.** The Kaggle release is one 90 GB zip, which would not fit on our disk. We wrote a
streaming converter (`depth/tools/prepare_flsea.py`):

1. It reads the zip's table of contents remotely through HTTP range requests.
2. It fetches each needed file with one range request, about 61 GB in total.
3. It checks every file's CRC and converts it on the fly:
   - RGB to lossless PNG;
   - depth to 16-bit PNG in millimetres, which is lossless to 0.5 mm and 9× smaller than the float TIFF.
4. It writes the split files.

The result is **21 GB on disk, with 0 failures**. The converter resumes after interruption, and it refreshes the
signed download URL if it expires.

## 4. Method

### 4.1 Backbone: ViT-UAR-T, unchanged

This is the same backbone as our SUIM semantic-segmentation model.

| Component | Description |
|---|---|
| Input stem | HFCP (high-frequency component prior) + 16 × 16 patch embedding; DeiT-T ImageNet-1K initialisation |
| ViT | 12 blocks, width 192, 3 heads; **global attention in all blocks** (dense-prediction layout, as for SUIM) |
| **SRA 2×2** (ours) | in blocks 2, 5, 8 and 11: queries at full resolution, keys/values from 2×2-pooled tokens; reuses the pretrained `qkv`/`proj`, so it adds **0 parameters** |
| DAM (detail branch) | CNN branch at strides 4/8/16/32; **A2** (ours): the stride-4 projection `fc1` is a trained rank-32 factorisation |
| VDCF | 4 interaction stages (deformable-attention injector/extractor) between the ViT and the detail branch |
| Output | F1–F4 at strides 4, 8, 16 and 32, 192 channels each |
| **A1** (ours, export) | the two HFDConv kernels of `fc2`–`fc4` merged into one 3×3 conv; exact (output difference 0.0) |

**Why this backbone suits depth:**

- It already outputs the four-level spatial pyramid that depth decoders consume.
- It combines global context (ViT) with local detail (CNN branch), the structure DepthFormer found effective for depth.
- With SRA, global attention stays cheap at depth-estimation resolutions.

### 4.2 Head: light DPT-style decoder (2.32M parameters)

DPT (Ranftl et al., ICCV 2021) is the standard depth head for ViTs; Depth Anything uses it too. DPT's "reassemble"
stage turns ViT tokens into spatial maps. ViT-UAR already outputs spatial maps, so that stage is replaced by 1×1
projections.

```
F4 (1/32) ─ 1×1 conv ─► RCU ─────────────────────────► ↑ ─ 1×1 ─► R4 (1/16)
F3 (1/16) ─ 1×1 conv ─► RCU ─► (+ R4) ─► RCU ─► ↑ ─ 1×1 ─► R3 (1/8)
F2 (1/8)  ─ 1×1 conv ─► RCU ─► (+ R3) ─► RCU ─► ↑ ─ 1×1 ─► R2 (1/4)
F1 (1/4)  ─ 1×1 conv ─► RCU ─► (+ R2) ─► RCU ─► ↑ ─ 1×1 ─► R1 (1/2)
R1 ─► 3×3 conv (128→64) ─► ↑×2 ─► 3×3 conv (64→32) ─► ReLU ─► 1×1 conv (32→1) ─► 20 m × sigmoid ─► depth (H × W)
RCU(x) = x + Conv3×3(ReLU(Conv3×3(ReLU(x))))        D = 128 decoder channels, bilinear upsampling
```

| Part | Parameters |
|---|---:|
| 4 projections (1×1, 192 → 128) | 0.10M |
| 7 residual conv units | 2.06M |
| fusion 1×1 convs + output head | 0.16M |
| **Head total** | **2.32M** |
| **ViT-Depth total** | **12.39M as trained, 11.29M after A1** |

**Design choices:**

- **D = 128 rather than DPT's 256** keeps the head small: a 256-channel head on a larger backbone would add about 13M
  parameters.
- **Bounded output:** 20 m × sigmoid, with predictions clamped above 1 mm so the log in the loss is always defined.
- **Output bias initialised to about 3 m,** a typical scene depth, instead of 10 m (max depth / 2), so training
  starts from sensible predictions.

### 4.3 Loss

Scale-invariant log loss (SILog), as used by BTS, AdaBins and UW-Depth, computed on valid pixels only:

$$L = \alpha\sqrt{\tfrac{1}{T}\textstyle\sum_i g_i^2 - \lambda\big(\tfrac{1}{T}\sum_i g_i\big)^2},\qquad g_i=\log\hat d_i-\log d_i,\ \alpha=10,\ \lambda=0.85$$

An optional multi-scale gradient-matching term on the log-depth error is implemented but switched off (weight 0)
for the reported run.

### 4.4 Underwater-aware augmentation

Underwater, red light fades with distance, so **colour itself carries depth information**. Standard colour jitter
(hue and saturation) would destroy that cue. Our augmentation therefore:

- changes **brightness (×0.8–1.2), contrast (×0.8–1.2) and gamma (0.9–1.1) equally on all three channels**, which
  preserves channel ratios;
- changes **per-channel gains by only ±5 %**, as a mild white-balance change;
- adds **horizontal flips**;
- uses **no hue or saturation jitter, no vertical flip, and no crop or scale jitter.** The whole frame is resized,
  so the field of view, and hence the metric scale, matches test time. The depth map is resized with nearest
  neighbour, so no depth values are invented.

### 4.5 Training recipe

| Setting | Value | Reason |
|---|---|---|
| Input | 384 × 608 | FLSea's 1.59 aspect ratio; divisible by 32; 912 tokens |
| Optimiser | AdamW, lr 1e-4, weight decay 0.05 (none on norms, biases, position/level embeddings) | the ViT-UAR recipe |
| Layer-wise lr decay | 0.9 per block (embeddings ×0.25, adapter modules ×1) | protects the pretrained ViT |
| Head learning rate | ×10 | the head is trained from scratch |
| Schedule | 25 epochs, batch 8 (48,375 iterations); 500-iteration linear warm-up, then polynomial decay (power 0.9) to 0 | |
| Precision | fp16 mixed precision; attention softmax and the stride-4 path kept in fp32 | avoids fp16 overflow |
| Model selection | after every epoch, by validation AbsRel; both best and last checkpoints are tested | the test sites stay unseen |
| Hardware | 1 × A40, shared with another training job; 12 GB memory cap; peak 5.8 GB | |
| Training time | **9.56 h** (0.63 s per iteration) | |

## 5. Evaluation protocol and metrics

Metrics are computed per image on valid ground-truth pixels (ground truth > 1 mm) and averaged over images; the
distance bands are the exception, pooling pixels over all images. Predictions are upsampled bilinearly to the full
ground-truth resolution (608 × 968). We also evaluate at UW-Depth's 240 × 320 output resolution.

| Group | Metric | Definition |
|---|---|---|
| **UW-Depth's metrics** (the comparison) | RMSE | √mean(p − g)², metres |
| | RMSE log | √mean(log p − log g)² |
| | SILog | √(mean d² − (mean d)²), d = log p − log g |
| | MARE (= AbsRel) | mean \|p − g\| / g |
| | ranges | full; ground truth < 5 m; < 1 m (and < 10 m) |
| Standard metrics | SqRel, log10, δ1 / δ2 / δ3 | the share of pixels with max(p/g, g/p) < 1.25ᵏ |
| **Our additional metrics** | scale error | \|log(median p / median g)\|: how far the metric scale is off |
| | median-scaled AbsRel / RMSE / δ1 | after rescaling the prediction by median g / median p: structure accuracy without scale error |
| | boundary AbsRel / RMSE | pixels within 2 px of a ground-truth depth discontinuity (> 5 % jump between neighbours) |
| | error by distance | AbsRel, RMSE and δ1 in bands 0–1, 1–2, 2–5, 5–10 and 10–20 m |
| | per site | all metrics separately for u_canyon and sub_pier |
| Efficiency | parameters, GMACs, FPS, peak memory | `tools/benchmark.py` |

## 6. Experiments and results

### 6.1 Smoke test and go/no-go rule

Before committing to a 9.5-hour run, we ran a 1.9-hour smoke test: 5 epochs, with the learning-rate schedule
compressed so that it still decayed to zero. The decision rule was written in the research log (§60) **before** the
run. It was applied to full-range RMSE and MARE against UW-Depth:

| Result | Decision |
|---|---|
| both better, or both at most 15 % worse | GO |
| either more than 25 % worse | STOP |

| Run | RMSE | RMSE log | SILog | MARE | Validation AbsRel |
|---|---:|---:|---:|---:|---:|
| Smoke, 5 epochs | 0.631 | 0.170 | 0.122 | 0.140 | 0.085 |
| UW-Depth | 0.596 | 0.171 | 0.127 | 0.137 | – |

RMSE was 5.8 % worse and MARE 2.1 % worse, so the verdict was **GO**, and the full run was started.

### 6.2 Full run: all metrics on the test sites (3,986 images)

**UW-Depth's metrics**, best checkpoint (epoch 19) at ground-truth resolution, with the last checkpoint (epoch 25)
and the 240 × 320 resolution for comparison:

| Range | Checkpoint | RMSE (m) | RMSE log | SILog | MARE |
|---|---|---:|---:|---:|---:|
| full | best | 0.625 | 0.169 | 0.123 | 0.136 |
| full | last | 0.617 | 0.169 | 0.121 | 0.137 |
| full | best, 240 × 320 | 0.624 | 0.168 | 0.123 | 0.135 |
| full | UW-Depth | 0.596 | 0.171 | 0.127 | 0.137 |
| < 5 m | best | 0.401 | 0.153 | 0.102 | 0.131 |
| < 5 m | last | 0.394 | 0.153 | 0.098 | 0.133 |
| < 5 m | last, 240 × 320 | 0.391 | 0.152 | 0.098 | 0.132 |
| < 5 m | UW-Depth | 0.390 | 0.157 | 0.102 | 0.134 |
| < 1 m | best | 0.206 | 0.197 | 0.046 | 0.217 |
| < 1 m | last | 0.205 | 0.197 | 0.044 | 0.217 |
| < 1 m | UW-Depth | 0.263 | 0.254 | 0.049 | 0.281 |

The result does not depend on which checkpoint is chosen: the last checkpoint is as good as the best, and is slightly
better on RMSE.

**Standard metrics** (best checkpoint):

| Range | SqRel | log10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|
| full | 0.097 | 0.058 | 0.830 | 0.985 | 0.994 |
| < 10 m | 0.089 | 0.058 | 0.833 | 0.986 | 0.995 |
| < 5 m | 0.069 | 0.056 | 0.840 | 0.990 | 0.997 |
| < 1 m | 0.067 | 0.082 | 0.653 | 0.961 | 0.998 |

**Our additional metrics** (best checkpoint):

| Range | Scale error | AbsRel, median-scaled | RMSE, median-scaled | δ1, median-scaled | Boundary AbsRel | Boundary RMSE |
|---|---:|---:|---:|---:|---:|---:|
| full | 0.110 | 0.090 | 0.566 | 0.923 | 0.186 | 1.155 |
| < 5 m | 0.110 | 0.081 | 0.315 | 0.939 | 0.177 | 0.655 |
| < 1 m | 0.181 | 0.037 | 0.046 | 0.988 | 0.271 | 0.261 |

**Per test site** (best checkpoint, full range):

| Site | Images | RMSE | RMSE log | SILog | AbsRel | δ1 | Scale error |
|---|---:|---:|---:|---:|---:|---:|---:|
| u_canyon (Mediterranean) | 2,895 | 0.643 | 0.167 | 0.125 | 0.127 | 0.847 | 0.099 |
| sub_pier (Red Sea) | 1,091 | 0.577 | 0.173 | 0.118 | 0.160 | 0.785 | 0.139 |

**Error by distance** (best checkpoint, pixels pooled):

| Band | Pixels | AbsRel | RMSE (m) | δ1 |
|---|---:|---:|---:|---:|
| 0–1 m | 96.9M | 0.199 | 0.212 | 0.678 |
| 1–2 m | 713.6M | 0.132 | 0.272 | 0.855 |
| 2–5 m | 939.4M | 0.125 | 0.534 | 0.841 |
| 5–10 m | 166.5M | 0.169 | 1.434 | 0.758 |
| 10–20 m | 11.2M | 0.268 | 4.224 | 0.532 |

**Validation curve** (full-range AbsRel per epoch):

```
epoch  1: 0.130   5: 0.091   6: 0.072   10: 0.097   13: 0.077   17: 0.074   19: 0.072 (best)   23: 0.072   25: 0.073
```

## 7. Analysis

1. **Where we win.** ViT-Depth beats UW-Depth on RMSE log and MARE at every range, and on SILog except below 5 m (a
   tie). Below 1 m it is better on every metric, by more than 20 % on RMSE, RMSE log and MARE.
   - This is the range most relevant to obstacle avoidance and manipulation.
   - We read this as the backbone's global context and multi-scale detail paying off: the shape and relative layout
     of the scene are predicted well.
2. **Where we lose, and why.**
   - Absolute RMSE is 2.8–4.9 % worse. RMSE is dominated by distant pixels: 1.43 m RMSE at 5–10 m and 4.22 m at
     10–20 m, where visibility underwater is poor.
   - The scale-error metric shows the remaining error is mainly a **global metric-scale** error (0.110). Removing it
     by median scaling brings AbsRel from 0.136 down to 0.090.
   - SILog with λ = 0.85 deliberately tolerates part of a global scale error, while UW-Depth trains with an
     additional RMSE term (weight 0.3) that penalises it directly.
   - This points to a clear, cheap fix: add a scale-aware term to the loss (section 9).
3. **Generalisation to unseen sites.**
   - Validation (seen sites, held-out frames) reached AbsRel 0.072; the unseen test sites reach 0.136.
   - Going from 5 to 25 epochs improved validation a lot (0.085 → 0.072) but the test sites only a little
     (MARE 0.140 → 0.136).
   - The bottleneck is site-to-site domain shift, not under-training. Synthetic or multi-dataset pre-training is the
     natural next step.
4. **Robustness across sites.**
   - The two test sites are in different seas and behave differently. u_canyon (Mediterranean) is better than
     UW-Depth's overall numbers on RMSE log, SILog and MARE (0.167 / 0.125 / 0.127).
   - sub_pier (Red Sea: caustics, fish, ambient light changes) is harder: MARE 0.160 and a higher scale error
     (0.139 vs 0.099), although its SILog (0.118) is still the better of the two.
   - UW-Depth reports no per-site numbers, so this breakdown can only be compared within our own model.
5. **Efficiency.** 12.39M parameters (11.29M after export) against UW-Depth's 15.6M, with one backbone shared with
   detection and segmentation.

## 8. What was implemented (code)

Everything is in `vit-uar/depth/`, built on the ViT-UAR backbone code in `vit-uar/vituar/` and `vit-uar/detection/`.

| File | What it does |
|---|---|
| `vitdepth/model.py` | ViT-Depth: builds the ViT-UAR backbone (or the original ViT-UWA for the baseline) and the DPT head (residual conv units, fusion blocks, metric output) |
| `vitdepth/losses.py` | SILog loss and the optional multi-scale log-depth gradient loss, on valid pixels |
| `vitdepth/data.py` | FLSea-VI dataset, underwater-aware augmentation, full-resolution ground truth for evaluation |
| `vitdepth/metrics.py` | all metrics: UW-Depth's, the standard set, scale error, median-scaled, boundary, distance bands, per site; table formatting |
| `vitdepth/optim.py` | AdamW parameter groups with layer-wise lr decay, head lr multiplier, no-decay rules; warm-up + polynomial schedule |
| `vitdepth/engine.py` | evaluation loop (resolution handling, optional flip averaging, saving predictions), checkpoints, UW-Depth reference numbers and comparison printout, CPU fallback for deformable attention |
| `tools/prepare_flsea.py` + `tools/remote_zip.py` | streamed, CRC-checked, resumable download and conversion of FLSea-VI from the 90 GB Kaggle zip; split files |
| `tools/train.py` | training with fp16, auto-resume, validation each epoch, best/last checkpoints, final test of both checkpoints; GPU memory cap for shared GPUs; CPU dry-run mode |
| `tools/test.py` | evaluate any checkpoint (flip test, 240 × 320 resolution, saving predictions) |
| `tools/benchmark.py` | parameters (trained and exported), GMACs including attention products, FPS and peak memory |
| `tools/export.py` | A1 merge for deployment, with an exactness check |
| `tools/demo.py` | depth maps (colour + 16-bit millimetres) for any images |
| `tests/check_depth.py` | 18 CPU checks: build, parameter counts, pretrained loading, forward/backward, optimiser groups, metric correctness, export exactness, data loading |
| `configs/` | `vit_depth_tiny_flsea.py` (ViT-Depth) and `vit_uwa_tiny_depth_flsea.py` (same-head ViT-UWA-T baseline) |
| `run_train.sh` | background launcher (GPU selection, smoke mode, baseline) |

**Problems found and fixed along the way:**

- **Disk space.** The 90 GB dataset zip did not fit, so we stream only the needed files and store depth as 16-bit
  PNG: 21 GB in total.
- **cuDNN workspace on a shared GPU.** cuDNN's auto-tuner asked for 12.85 GB of scratch memory. It is now switched
  off when a memory cap is set, so the shared training job is never at risk.
- **An empty depth range crashed the comparison printout.** Ranges with no valid pixels are now skipped.

## 9. Limitations and next steps

**Limitations to state honestly:**

- **One training run (one seed).** The margins on MARE and SILog are small, so seed variance should be measured.
- **Comparison against published numbers.** UW-Depth's paper does not specify how it averages metrics (per image or
  per pixel) or how it caps depth. We used the standard per-image protocol at full resolution; the numbers at
  240 × 320 are nearly identical.
- **Test-time augmentation.** No flip averaging was used in the reported numbers.
- **One baseline still untrained.** The same-head ViT-UWA-T baseline config exists but has not been trained, so
  the backbone's own contribution to depth is not yet isolated.

**Next steps, in order of value:**

1. **Scale-aware loss.** Add an RMSE or L1 term, or lower λ, to target the measured scale error. This is the most
   likely way to also win on RMSE. One full run, about 9.5 h.
2. **Same-head ViT-UWA-T baseline.** Isolates the contribution of the ViT-UAR changes to depth. One run.
3. **Retrain UW-Depth's public code on our split.** Removes the evaluation-protocol caveat.
4. **2–3 seeds for the final configuration.**
5. **Zero-shot tests** on SQUID and Sea-thru for generalisation, and flip test-time augmentation on the existing
   checkpoint (evaluation only).

## 10. Where everything is

| What | Path |
|---|---|
| Code | `vit-uar/depth/` |
| Dataset | `vit-uar/datasets/FLSea-VI/` (21 GB; split files in `splits/`) |
| Trained model + all results | `vit-uar/outputs/depth/vit_depth_tiny_flsea/`: `best.pth` (epoch 19), `last.pth`, `test_results.txt` / `.json`, `train.log`, `val.jsonl` |
| Smoke run | `vit-uar/work_dirs/vit_depth_tiny_flsea_smoke5ep/` |
| Research log | `research/research_log.md`, §60 (plan, decision rule fixed before the results, smoke result, full result) |

## References

- L. Ebner, G. Billings, S. Williams, *Metrically Scaled Monocular Depth Estimation through Sparse Priors for Underwater Robots*, ICRA 2024 (UW-Depth). arXiv:2310.16750; code: github.com/ebnerluca/uw_depth
- Y. Randall, T. Treibitz, *FLSea: Underwater Visual-Inertial and Stereo-Vision Forward-Looking Datasets*. arXiv:2302.12772; data: kaggle.com/datasets/viseaonlab/flsea-vi
- R. Ranftl, A. Bochkovskiy, V. Koltun, *Vision Transformers for Dense Prediction* (DPT), ICCV 2021
- D. Eigen, C. Puhrsch, R. Fergus, *Depth Map Prediction from a Single Image using a Multi-Scale Deep Network*, NeurIPS 2014 (SILog, standard metrics)
- J. H. Lee et al., *From Big to Small: Multi-Scale Local Planar Guidance for Monocular Depth Estimation* (BTS), 2019
- Y. Ding et al., *WaterMono*, IEEE TIM 2025; H. Cai, C. Metzler, *Real-World Benchmarking and Synthetic Fine-Tuning of Monocular Metric Depth Estimation in Underwater Environments*, 2025
- Y. Jia et al., *ViT-UWA: Vision Transformer Underwater-Adapter for Dense Predictions Beneath the Water Surface*, IEEE TIP 2026
