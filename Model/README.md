# Unrolled MRI Reconstruction with Data Consistency (fastMRI single-coil knee)

A compact, physics-aware deep-learning pipeline that reconstructs knee MRI images from
**4x-accelerated (undersampled) k-space**. It is the baseline for a larger research project:
the goal here is a correct, reproducible reference implementation that later ideas can be
measured against.

> **Status:** the implementation is complete and has passed an end-to-end smoke test on synthetic
> phantoms. Training on the real fastMRI data has **not** been run yet, so there are no scientific
> results so far.

---

## Table of contents

1. [The problem in one page](#1-the-problem-in-one-page)
2. [What the model does](#2-what-the-model-does)
3. [Project structure](#3-project-structure)
4. [How the code works, module by module](#4-how-the-code-works-module-by-module)
5. [Installation](#5-installation)
6. [Preparing the fastMRI data](#6-preparing-the-fastmri-data)
7. [Running the pipeline](#7-running-the-pipeline)
8. [Configuration reference](#8-configuration-reference)
9. [Outputs and metrics](#9-outputs-and-metrics)
10. [Experimental-protocol guarantees](#10-experimental-protocol-guarantees)
11. [Known limitations and open points](#11-known-limitations-and-open-points)
12. [Roadmap](#12-roadmap)

---

## 1. The problem in one page

An MRI scanner does not record an image directly. It measures the image's **2-D Fourier
transform**, called **k-space**:

```
image  x  ──FFT──►  k-space  y = F x
```

Acquiring k-space line by line is slow. To **accelerate** the scan, we skip lines and keep only a
subset, chosen by a binary **mask** `M`:

```
measured k-space   y_M = M ⊙ F x
```

With acceleration `R = 4`, only ~25% of the columns are acquired. The naive reconstruction is
the **zero-filled** image: set the missing lines to zero and apply the inverse FFT:

```
x_zf = F⁻¹ y_M
```

This produces blurring and aliasing artifacts. The task is to recover `x` from `y_M`, an
ill-posed inverse problem, using a neural network that has learned what knee anatomy looks like.

Two facts drive the design:

- **The low frequencies (center of k-space) carry most of the contrast and energy.** The mask
  therefore always keeps a contiguous center band and samples the remaining columns at random.
- **The acquired coefficients are known exactly.** Whatever the network predicts, the final
  image should agree with the data actually measured. This is **data consistency (DC)**.

---

## 2. What the model does

The model is an **unrolled network**: a fixed number of iterations ("cascades") of an iterative
reconstruction algorithm, each with its own learned denoiser:

```
               ┌──────────── cascade 1 ────────────┐       ┌── cascade 2 ──┐    ┌── cascade 3 ──┐
y_M ─► F⁻¹ ─► x0 ─► [Residual CNN] ─► [Data Consistency] ─► x1 ─► CNN ─► DC ─► x2 ─► CNN ─► DC ─► x̂
                                            ▲                          ▲                  ▲
                                         y_M, M                     y_M, M             y_M, M
```

**Residual CNN** (`src/models/residual_cnn.py`): complex images become two real channels
(real, imaginary). Each cascade applies

```
Conv3x3(2→16) → ReLU → Conv3x3(16→32) → ReLU → Conv3x3(32→16) → ReLU → Conv3x3(16→2)
```

and adds the result back to its input (`x + CNN(x)`), so the network learns a **correction**
rather than the whole image. The three cascades have **independent weights**.

**Hard data consistency** (`src/models/data_consistency.py`): after each CNN, the image goes to
k-space and every acquired coefficient is **replaced** by the measured value. The network's
prediction is kept only where nothing was measured:

```
k̂ = F x_cnn
k_dc = M ⊙ y_M + (1 − M) ⊙ k̂
x_dc = F⁻¹ k_dc
```

This guarantees that the output matches the measurements to floating-point precision.
It assumes **noise-free** measurements; see [limitations](#11-known-limitations-and-open-points).

**Ablation model**: the same architecture **without** the DC steps, trained separately. Comparing
the two isolates how much data consistency contributes.

**Training objective**: L1 loss between the magnitude of the reconstruction `|x̂|` and the target
magnitude `|F⁻¹ y_full|`, where `y_full` is the fully sampled k-space. Both are **center-cropped
to 320×320** (`data.crop_size`). The network and DC still run on the full 640×368 grid, because
DC needs every k-space coefficient. Only the loss and image metrics look at the central region.

**Reference = ESC.** For single-coil fastMRI, `crop(|F⁻¹ y_full|)` equals the file's
`reconstruction_esc`. This was checked on 11 validation volumes: NMSE ≈ 1e-14, correlation 1.0000.
The single-coil k-space was itself emulated from the multi-coil data with ESC, so ESC is the only
reference consistent with it. `reconstruction_rss` comes from the multi-coil combination and differs
in structure and intensity: a *perfect* fully-sampled reconstruction still scores NMSE 0.009–0.12
against RSS. It is therefore not used.

Every experiment compares three methods:

| Method        | What it is                                       |
|---------------|--------------------------------------------------|
| `zero_filled` | `F⁻¹ y_M`, no learning (lower bound)             |
| `main`        | 3 cascades of CNN + hard DC                      |
| `ablation`    | 3 cascades of CNN, **no** DC                     |

---

## 3. Project structure

```
.
├── configs/
│   ├── base.yaml            # real fastMRI experiment (30 epochs, auto device)
│   └── smoke.yaml           # 1-epoch CPU run on synthetic data (pipeline check only)
├── src/                     # the library: everything reusable lives here
│   ├── transforms.py        # centered orthonormal FFT/IFFT, complex <-> 2-channel
│   ├── masks.py             # reproducible Cartesian undersampling masks
│   ├── data.py              # HDF5 loading, undersampling and normalization per slice
│   ├── metrics.py           # NMSE, PSNR, SSIM, k-space residual
│   ├── experiment.py        # config, seeding, train loop, checkpoints, evaluation
│   ├── reporting.py         # CSV tables, figures, Markdown report
│   └── models/
│       ├── residual_cnn.py      # 2-16-32-16-2 residual CNN
│       ├── data_consistency.py  # hard k-space replacement
│       └── unrolled.py          # UnrolledReconstructor (cascades of CNN + DC)
├── scripts/                 # command-line entry points (run from the project root)
│   ├── inspect_data.py      # validate .h5 files and draw a k-space/mask/zero-filled figure
│   ├── create_splits.py     # train/validation/test manifests by volume (or patient)
│   ├── train.py             # train the `main` or `ablation` variant
│   ├── evaluate.py          # test-set metrics, figures, REPORT.md
│   ├── demo_physics.py      # sanity check of FFT, mask and DC on a synthetic image
│   └── create_synthetic_fastmri.py  # tiny fake .h5 volumes for the smoke test
├── tests/                   # pytest unit and integration tests
├── notebooks/
│   └── sujet_2_colab.ipynb  # the same pipeline, step by step, for Google Colab (GPU)
├── data/                    # datasets (NOT versioned)
├── outputs/                 # checkpoints, metrics, figures (NOT versioned)
└── requirements.txt
```

**Only `src/`, `scripts/`, `configs/`, `tests/`, `notebooks/` and `requirements.txt` are source
code.** `data/` and `outputs/` are generated or licensed content and stay out of git.
`data/synthetic_*` and `outputs/smoke/` exist only for the smoke test and can be deleted and
regenerated at any time (see [§7.6](#76-smoke-test-optional)).

---

## 4. How the code works, module by module

### `src/transforms.py`: the physics core

- `fft2c(image)` / `ifft2c(kspace)`: **centered**, **orthonormal** 2-D FFTs over the last two
  dimensions:
  - *Centered*: `ifftshift → fft2 → fftshift`, so the k-space origin (DC component) sits in the
    middle of the array, matching fastMRI's storage convention.
  - *Orthonormal* (`norm="ortho"`): energy is preserved (Parseval), so `ifft2c(fft2c(x)) == x`
    and image-domain and k-space norms are comparable.
- `center_crop(x, (h, w))`: crops the last two dimensions around the center. Works on torch or
  NumPy, real or complex.
- `complex_to_chan` / `chan_to_complex`: `[..., H, W]` complex ↔ `[..., 2, H, W]` real, because
  `Conv2d` works on real tensors.
- All functions use **PyTorch** (`torch.fft`), so they run on the GPU and gradients flow through
  them. This is what allows the DC layer to sit *inside* the network. (A NumPy FFT would break the
  autograd graph.)

### `src/masks.py`: undersampling

`cartesian_mask(H, W, acceleration=4, center_fraction=0.08, seed=42)` builds a boolean `[H, W]`
mask of **full columns** (phase-encoding lines):

1. Target number of columns: `round(W / acceleration)`.
2. A contiguous **center** block of `round(W × center_fraction)` columns is always kept.
3. The remaining columns are drawn **uniformly at random** with a fixed `seed`.

The effective acceleration is therefore exactly `R` (up to rounding). `effective_acceleration`
reports it, and `apply_mask` multiplies k-space by the mask.

### `src/data.py`: from HDF5 to training samples

Two datasets are stacked:

1. **`FastMRISingleCoilDataset`** indexes every slice of every `.h5` file: one example is
   `(file, slice_index)`. It checks that `kspace` exists, is 3-D `[slices, H, W]` (single-coil)
   and complex. It reads one slice at a time, so a whole volume is never loaded into memory.

2. **`ReconstructionDataset`** turns a fully sampled slice into a training example:

   ```
   full k-space ──► mask ──► measured k-space ──► zero-filled image
                                                        │
                       scale = 99th percentile of |zero-filled|
                                                        │
   returns: measured_kspace / scale, mask,              (full 640×368 grid)
            target = crop(|F⁻¹(full k-space)|) / scale  (320×320 = reconstruction_esc / scale)
   ```

   - **Undersampling is retrospective**: fully sampled data is masked in software.
   - **Normalization uses only the zero-filled input**, never the target, so no information from
     the ground truth leaks into preprocessing. The same normalization is available at inference
     time on a real accelerated scan.
   - **The target is computed from the same full k-space** (`|ifft2c(full)|`), then center-cropped
     to `crop_size` when it is set (fastMRI offset `(H − h) // 2`). With `[320, 320]` it matches
     `reconstruction_esc`, which is then also returned as `annotated_target` for checking. It is
     never used for training.
   - The model's output is cropped to the target's size inside the loss and the metrics
     (`center_crop` in `src/transforms.py`).

`read_manifest(path, root)` reads a split file (one `.h5` filename per line, `#` comments
allowed) and checks that every file exists.

### `src/models/`: the network

See [§2](#2-what-the-model-does). `UnrolledReconstructor(cascades=3, use_data_consistency=True)`
takes `(measured_kspace, mask)` and returns a **complex** image of the same shape.

### `src/metrics.py`: evaluation

All image metrics are computed on **magnitude** images after normalization:

| Metric       | Definition | Better |
|--------------|------------|--------|
| **NMSE**     | ‖ref − rec‖² / ‖ref‖² | lower |
| **PSNR**     | 10·log₁₀(range² / MSE), with `range = max(ref)` of the slice | higher |
| **SSIM**     | structural similarity (scikit-image), same `range` | higher (max 1) |
| **Residual** | ‖M ⊙ (F x̂ − y_M)‖ / ‖M ⊙ y_M‖: disagreement with the **measured** data | lower |

The residual is the physics check: `zero_filled` and `main` should be ~1e-7 (floating-point
precision), while `ablation` is free to deviate.

### `src/experiment.py`: training and evaluation logic

- `load_config`, `seed_everything` (Python, NumPy, Torch, CUDA), `resolve_device` (`auto` → CUDA
  if available).
- `run_epoch(model, loader, device, optimizer=None)`: one pass, training when an optimizer is
  given and validation otherwise; returns the mean magnitude-L1 loss.
- `save_checkpoint` / `load_checkpoint`: model + optimizer state + epoch + config + best
  validation loss, so a run can be resumed exactly.
- `evaluate_methods`: runs `zero_filled`, `main` and `ablation` on every test slice and returns
  three levels of results: **per slice**, **per volume** (mean over its slices) and **summary**
  (mean over volumes, each volume weighted equally).

### `src/reporting.py`: artifacts

CSV writer, training-curve plot, a 2×4 comparison figure (reference + three reconstructions, and
their absolute-error maps on a shared color scale), and the auto-generated `REPORT.md` with the
protocol, results table, interpretation checklist and limitations.

### `scripts/`

| Script | Purpose |
|--------|---------|
| `inspect_data.py <data_root>` | Validates every `.h5` (shape, dtype, reference key), writes `inventory.md` and a figure of the first volume's middle slice: full k-space, full image, mask, zero-filled. **Run it first on new data.** |
| `create_splits.py <data_root>` | Shuffles volumes with a seed and writes `train.txt` / `validation.txt` / `test.txt` (default 80/10/10). `--patient-attr patient_id` (fastMRI) or `--patient-regex` groups files by patient so that no patient appears in two splits. |
| `train.py --variant main\|ablation` | Trains one model. Saves `best.pt` (lowest validation L1), `last.pt` (every epoch), `history.csv` and `history.png`. `--resume last.pt` continues an interrupted run. |
| `evaluate.py` | Loads both `best.pt` checkpoints, evaluates on the **test** split, writes metrics (JSON + CSV), up to 8 comparison figures and `REPORT.md`. |
| `demo_physics.py` | Prints the FFT round-trip error, DC error and effective acceleration on a synthetic image; saves `outputs/demo_physics.png`. |
| `create_synthetic_fastmri.py <out>` | Writes tiny fastMRI-shaped phantom volumes, for pipeline tests only. |

### `tests/`

| File | Checks |
|------|--------|
| `test_physics.py` | FFT round trip, complex↔channel round trip, exact 4x acceleration with a kept center, mask reproducibility, DC preserves acquired coefficients |
| `test_model.py` | 3 independent cascades, gradients reach every parameter, the main model satisfies DC, the ablation does not |
| `test_metrics.py` | Metrics rank a corrupted image worse; zero-filled has ~0 residual |
| `test_experiment.py` | A training epoch runs; a checkpoint restores identical weights and epoch |
| `test_reporting.py` | Figures, CSV and report are produced; the smoke warning appears |

---

## 5. Installation

Requires Python ≥ 3.10. A CUDA GPU is strongly recommended for real training.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

For a CUDA build of PyTorch, install `torch` first by following https://pytorch.org/get-started/locally/
and then run the line above.

Check the installation:

```bash
python -m pytest -q
python scripts/demo_physics.py
```

`demo_physics.py` should report a round-trip error and a DC error around `1e-7`, and an effective
acceleration of about `4.0`.

---

## 6. Preparing the fastMRI data

The project expects the **fastMRI knee single-coil** dataset (NYU Langone, https://fastmri.med.nyu.edu/).
The dataset is licensed: **never commit or redistribute it.**

Each `.h5` file is one volume and contains:

| Key | Shape (typical) | Used? |
|-----|-----------------|-------|
| `kspace` | `[slices, 640, 368]` complex64 | **Yes**, the only required input |
| `reconstruction_esc` | `[slices, 320, 320]` float32 | No (different grid, see §4) |
| attributes (`acquisition`, `max`, `norm`, ...) | | No |

**Use only volumes with fully sampled k-space**, i.e. the official `singlecoil_train` and
`singlecoil_val` folders. The official `singlecoil_test` k-space is **already undersampled** and
has no ground truth, so it cannot be used here. The project builds its own test split from fully
sampled volumes.

Put the files where `configs/base.yaml` expects them, or change `data.root`:

```
data/fastmri/knee_singlecoil/
    file1000001.h5
    file1000002.h5
    ...
```

Then:

```bash
# 1. Validate the files and look at a slice
python scripts/inspect_data.py data/fastmri/knee_singlecoil --output outputs/data_inspection

# 2. Create reproducible splits (written to data/splits/)
python scripts/create_splits.py data/fastmri/knee_singlecoil --seed 42 --patient-attr patient_id
```

fastMRI filenames carry no patient ID, but each `.h5` file stores one in its `patient_id` root
attribute. Patients are scanned more than once: the 199 `singlecoil_val` volumes come from only
**96 patients** (most have both a PD and a PD-FS scan). `--patient-attr patient_id` therefore
splits **by patient**, so the two scans of one knee never land in different splits. Without it,
the split is by volume and leaks patients between train and test.

---

## 7. Running the pipeline

Run all commands from the project root.

### 7.1 Train the main model

```bash
python scripts/train.py --config configs/base.yaml --variant main
```

### 7.2 Train the ablation

```bash
python scripts/train.py --config configs/base.yaml --variant ablation
```

Each epoch prints `train_l1` and `validation_l1`. Checkpoints go to
`outputs/checkpoints/<variant>/`.

### 7.3 Resume an interrupted run

```bash
python scripts/train.py --variant main --resume outputs/checkpoints/main/last.pt
```

Training restarts at the next epoch with the same optimizer state and best-validation value,
and the earlier history is merged into `history.csv`.

### 7.4 Evaluate on the test split (once, at the end)

```bash
python scripts/evaluate.py --config configs/base.yaml
```

Defaults: `outputs/checkpoints/main/best.pt` and `outputs/checkpoints/ablation/best.pt`. Override
them with `--main-checkpoint` / `--ablation-checkpoint`.

### 7.5 Google Colab

There is no CUDA GPU on the development laptop (a CPU epoch takes ~1h50), so the real training runs
on Colab with `configs/colab.yaml`. Put the `.h5` volumes in `MyDrive/IRM/singlecoil_val/` (all of
them, or as many as Drive storage allows), open `notebooks/sujet_2_colab.ipynb` in Colab
(https://colab.research.google.com/github/Kassim123-11/RecRMI/blob/main/Model/notebooks/sujet_2_colab.ipynb)
and run it top to bottom. It clones this repository, copies the data to the VM's local disk, skips
incomplete uploads, creates patient-level splits from the volumes present and freezes them in
`MyDrive/IRM/outputs/splits/`, trains both variants with automatic resume, and writes checkpoints and
the evaluation to `MyDrive/IRM/outputs/`.

### 7.6 Smoke test (optional)

This checks that the whole pipeline runs, in about a minute on CPU, without the real data:

```bash
python scripts/create_synthetic_fastmri.py data/synthetic_fastmri
python scripts/create_splits.py data/synthetic_fastmri --output data/synthetic_splits
python scripts/train.py --config configs/smoke.yaml --variant main
python scripts/train.py --config configs/smoke.yaml --variant ablation
python scripts/evaluate.py --config configs/smoke.yaml \
    --main-checkpoint outputs/smoke/checkpoints/main/best.pt \
    --ablation-checkpoint outputs/smoke/checkpoints/ablation/best.pt
```

The resulting report is clearly marked *ENGINEERING SMOKE TEST ONLY*.

---

## 8. Configuration reference

`configs/base.yaml`:

```yaml
seed: 42                          # global RNG seed (Python, NumPy, Torch)
data:
  root: data/fastmri/knee_singlecoil
  split_dir: data/splits          # train.txt / validation.txt / test.txt
  acceleration: 4                 # R: keep ~1/R of the k-space columns
  center_fraction: 0.08           # fraction of columns always kept in the center
  mask_seed: 42                   # seed of the random columns
  crop_size: [320, 320]           # loss/metric region (= reconstruction_esc); null = full grid
model:
  cascades: 3                     # number of CNN (+DC) iterations
  channels: [2, 16, 32, 16, 2]    # documentation only, see §11
  data_consistency: true          # documentation only: --variant decides
training:
  epochs: 30
  batch_size: 1
  learning_rate: 0.001            # Adam
  num_workers: 0                  # DataLoader workers (raise on Linux for speed)
  device: auto                    # auto | cpu | cuda | cuda:0
  checkpoint_dir: outputs/checkpoints
  selection_metric: validation_l1 # documentation only: always validation L1
evaluation:
  output_dir: outputs/evaluation
  data_range: reference_max       # PSNR/SSIM range = max of each reference slice
  dataset_label: authorized NYU fastMRI knee single-coil
  scientific_results: true        # false adds the "smoke test" warning to the report
```

---

## 9. Outputs and metrics

```
outputs/
├── checkpoints/{main,ablation}/
│   ├── best.pt          # lowest validation L1 → used for evaluation
│   ├── last.pt          # latest epoch → used for --resume
│   ├── history.csv      # epoch, train_l1, validation_l1
│   └── history.png      # learning curves
└── evaluation/
    ├── metrics.json     # all three levels below
    ├── slice_metrics.csv
    ├── volume_metrics.csv
    ├── summary.csv      # the headline table
    ├── figures/*.png    # reference / reconstructions / error maps
    └── REPORT.md        # protocol + table + checklist + limitations
```

How to read the results:

- **main vs zero_filled**: what the learned prior adds.
- **main vs ablation**: what data consistency adds.
- **residual of main ≈ 1e-7**: DC is working. If it is much larger, something is wrong.
- **Error maps**: look for removed anatomy, hallucinated structures and edge artifacts, and
  inspect the *worst* volume as well as the average.

---

## 10. Experimental-protocol guarantees

- **No test leakage**: checkpoints are selected on validation L1 only, and the test split is
  touched once by `evaluate.py`.
- **No target leakage in preprocessing**: normalization uses the zero-filled input only.
- **Split by patient** (`--patient-attr patient_id`): no patient, and therefore no volume or
  slice, spans two splits.
- **Fair aggregation**: slices are averaged within each volume, then volumes are weighted equally,
  so large volumes do not dominate.
- **Reproducibility**: fixed seeds for splits, masks and training. The config is stored inside
  every checkpoint.

---

## 11. Known limitations and open points

These are useful to know before building on the baseline, and some are natural research
directions.

| Point | Detail |
|-------|--------|
| **One fixed mask** | The same `mask_seed` is used for every slice, train and test alike, so the model sees one sampling pattern. Random masks per slice usually generalize better. |
| **Hard DC assumes no noise** | Measured coefficients are copied verbatim. A learnable *soft* DC (`k = (k̂ + λ y)/(1 + λ)`) handles noise. |
| **Small CNN** | About 10k parameters per cascade with a hard-coded architecture. `model.channels` in the config is not read. |
| **Magnitude-only loss** | Phase is unsupervised. |
| **batch_size = 1** | fastMRI volumes do not all share the same width, so batching needs cropping or padding. |
| **Patient-level split relies on `patient_id`** | It is a hashed attribute inside each file; if a dataset copy lacks it, only a volume split is possible (see §6). |
| **Retrospective undersampling** | Simulated undersampling, not a prospectively accelerated scan. Image metrics do not prove diagnostic quality. |
| **Speed** | Every `__getitem__` reopens the HDF5 file. This is simple and safe, but I/O-bound on large runs. |

---

## 12. Roadmap

- [x] Physics core: centered FFT, masks, hard data consistency, with tests
- [x] Unrolled model + ablation, training, resume, evaluation, reporting
- [x] End-to-end smoke test on synthetic data
- [ ] Inspect the real fastMRI single-coil data and create the splits
- [ ] Train `main` and `ablation`, evaluate and analyze the baseline results
- [ ] Research extensions (to be defined)

---

## Acknowledgements

Data: fastMRI, NYU Langone Health / Meta AI. Zbontar et al., *fastMRI: An Open Dataset and
Benchmarks for Accelerated MRI*, arXiv:1811.08839.
Unrolled networks with data consistency: Schlemper et al., *A Deep Cascade of Convolutional
Neural Networks for Dynamic MR Image Reconstruction*, IEEE TMI 2018.
