# Integration of Patterns Reconstructed by Convolutional Neural Networks into Multiple-Point Simulation

Karla Ximena Morales Rodríguez and Marcelo Monteiro da Rocha  
Institute of Geosciences, University of São Paulo, Brazil

This repository organizes the provided Python CNN inpainting workflow and adds an R-compatible pattern export. It is a **partial computational workflow**: the original SIMDISPAT and SNESIM simulation implementations, training images and experimental outputs are not included. The continuous CNN is an adaptation of the supplied categorical architecture, not a verified reproduction of the original continuous model.

## Configuration

| Parameter | Categorical | Continuous |
|---|---:|---:|
| TI dimensions | 101 × 101 | 200 × 200 |
| Template dimensions | 19 × 19 | 21 × 21 |
| Requested masking | 20% | 15% |
| Masked pixels per template | 72 | 66 |
| Effective masking | 19.9446% | 14.9660% |
| All extracted templates | 6,889 | 32,400 |
| Batch size | 32 | 32 (adapted setting) |
| Seed | 42 | 42 |
| TRAIN center columns (zero-based) | 9–60 | Set from original experiment |
| TEST center columns (zero-based) | 79–91 | Set from original experiment |
| Training epochs | 200 | Set from original experiment |
| Learning rate | 0.0002 | Set from original experiment |
| patpercent in Python | Not applied | Not applied |

The categorical split produces 4,316 TRAIN patterns, 1,079 TEST patterns and 1,494 excluded patterns. Coordinate shuffling, independent masks, weighted cross-entropy over complete training templates and evaluation restricted to masked TEST pixels follow the supplied categorical code. Input validation now rejects unexpected facies codes instead of silently converting them to class zero.

The continuous workflow normalizes the TI to [0, 1] and uses a one-channel CNN output. Confirm the continuous architecture, output activation, training loss, loss region, coordinate order, spatial split and training settings against the original code before using this adaptation for scientific reproduction. The original continuous spatial boundaries and CNN training implementation were not supplied in the files available for this organization. Do not use the older random split for a manuscript that specifies spatial separation.

## Installation

Python 3.10 or later and the libraries listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

In Google Colab, upload the Python files and the original TI data file. Run the commands below with a leading `!` in a notebook cell. GPU acceleration is recommended for full training.

## Workflow

1. Load the TI and check its dimensions and values.
2. **2A:** extract all valid complete templates; **2B:** create X, M and Y, with a separate random mask for every template.
3. Separate TRAIN and TEST spatially, excluding the intervening template centers.
4. Train the CNN with TRAIN only.
5. Evaluate only the masked pixels of TEST.
6. Optionally project predictions onto the full TI for illustration. This is not an independent evaluation or an input to the Article 2 simulations. The categorical majority-vote illustration is adapted from the supplied Step 6; the continuous illustration uses averaging and is optional.
7. Export the complete paired TRAIN pattern databases to R, preserving known pixels, pattern coordinates and ordering.

## Categorical experiment

```bash
python cnn_patterns.py --kind categorical --input categorical.dat --output output/categorical
```

## Continuous experiment

Replace the placeholders with the confirmed values from the original continuous experiment. The one-channel network in this repository has the same encoder-decoder structure as the categorical network; verify whether this matches the original regression model.

```bash
python cnn_patterns.py --kind continuous --input stn.dat --output output/continuous \
  --train-max-col TRAIN_MAX_COL --test-min-col TEST_MIN_COL \
  --epochs EPOCHS --learning-rate LEARNING_RATE \
  --continuous-loss LOSS --continuous-loss-region REGION \
  --continuous-output ACTIVATION --coordinate-order ORDER
```

Accepted settings: LOSS = mse or mae; REGION = full or hidden; ACTIVATION = linear or sigmoid; ORDER = shuffled or row-major. Do not choose arbitrary settings and describe them as the original experiment. For datasets with other original training settings, use the export function directly with the already trained model instead.

## Step 7 — Export from an existing notebook

If you have already trained your original CNN in Colab, you do not need to retrain. Upload `export_patterns.py` to the notebook workspace and call its function directly.

Categorical (using the variable names from the supplied notebook):

```python
from export_patterns import export_pattern_banks

export_pattern_banks(
    modelo, X_cat, M_cat, Y_cat, coords_bank, train_indices,
    "output/categorical/simulation_banks", kind="categorical"
)
```

Continuous (replace the model, tensor and split variable names with those in your actual continuous notebook):

```python
export_pattern_banks(
    modelo_cont, X_cont, M_cont, Y_cont, coords_bank_cont,
    train_indices_cont, "output/continuous/simulation_banks",
    kind="continuous", min_val=min_val, max_val=max_val,
    original_ti=ti_original_cont
)
```

The continuous model in the example must return a tensor of shape [batch, 1, K, K] containing predictions on the normalized scale. When the raw TI is supplied, the original-scale values of known pixels are retained exactly in the exported banks.

For Article 2, export **all TRAIN templates, without subsampling**. TEST and spatially excluded patterns must not be present in either simulation bank. If you want the full extraction separately for diagnostic purposes, add `--export-all-diagnostic` when launching the script. Those additional files must not be used as the Article 2 simulation banks.

Each simulation bank directory contains:

- `patdb_T.dat`: complete original TRAIN templates; one row per template.
- `patdb_CNN.dat`: corresponding reconstructed TRAIN templates; only masked pixels replaced.
- `pattern_coordinates.csv`: one-based paired pattern ID, zero-based source index and zero-based center coordinates.
- `metadata.json`: template dimensions, scale and export details.

Rows are space-delimited without a header. Each row has K² values in row-major order. Categorical values are class IDs 0–3. Continuous values are exported in original units when the normalization limits are supplied.

## Import into R

```r
source("read_pattern_banks.R")
banks <- read_pattern_banks("output/categorical/simulation_banks", 19)
patdb_T <- banks$patdb_T
patdb_CNN <- banks$patdb_CNN

# Check the corresponding first templates visually or numerically.
original <- pattern_matrix(patdb_T, 1, 19)
reconstructed <- pattern_matrix(patdb_CNN, 1, 19)
```

For continuous data, use the continuous output path and template size 21.

The generic R reader imports the exported matrices; direct compatibility with a particular SIMDISPAT implementation depends on its expected pattern layout, facies coding and index conventions. Use the original SIMDISPAT selection procedure with `patpercent = 0.35` and the same selected indices in both databases. The helper `select_matching_patterns` applies indices already obtained from that procedure; it does not impose a new sampling method.

## Reproducibility

This package contains no fabricated simulation results. It was organized from the supplied categorical Python code; the continuous adaptation and the new interchange format require verification against the original continuous CNN and SIMDISPAT R workflow. Code outside the provided portions is not represented as available here.
