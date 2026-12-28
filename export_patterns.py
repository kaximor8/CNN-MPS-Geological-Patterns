"""Step 7: export paired original and CNN-reconstructed patterns to R."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


def export_pattern_banks(model, X, M, Y, coordinates, indices, output_dir,
                         *, kind, batch_size=256, original_ti=None,
                         min_val=None, max_val=None, purpose="simulation_train"):
    """Write one complete template per row, keeping the same order in both banks.

    X, M, Y have shape (N, 1, K, K); coordinates are zero-based centers.
    For Article 2, pass train_indices (not all extraction indices).
    Continuous predictions are converted from normalized to original units
    when min_val and max_val are supplied. No patpercent selection is made.
    """
    if kind not in ("categorical", "continuous"):
        raise ValueError("Unknown data type.")
    if X.shape != M.shape or X.shape != Y.shape or X.ndim != 4:
        raise ValueError("X, M and Y must have matching N x 1 x K x K shapes.")
    if X.shape[1] != 1 or X.shape[2] != X.shape[3] or X.shape[2] % 2 != 1:
        raise ValueError("Expected single-channel, odd, square templates.")
    coordinates = np.asarray(coordinates, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if coordinates.shape != (len(Y), 2):
        raise ValueError("Coordinate count does not match the patterns.")
    if (not len(indices) or len(np.unique(indices)) != len(indices)
            or indices.min() < 0 or indices.max() >= len(Y)):
        raise ValueError("Invalid template indices.")
    if (min_val is None) != (max_val is None):
        raise ValueError("Supply both normalization limits or neither.")
    if min_val is not None and (not np.isfinite([min_val, max_val]).all()
                                or max_val <= min_val):
        raise ValueError("Invalid normalization limits.")
    if kind == "categorical" and min_val is not None:
        raise ValueError("Categorical patterns use class codes, not scaling.")
    if kind == "continuous" and original_ti is not None and min_val is None:
        raise ValueError("Original-scale TI requires normalization limits.")
    if original_ti is not None:
        original_ti = np.asarray(original_ti)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = X.shape[-1]
    h = k // 2
    fmt = "%d" if kind == "categorical" else "%.17g"
    device = next(model.parameters()).device
    loader = DataLoader(Subset(TensorDataset(X, M, Y), indices.tolist()),
                        batch_size=batch_size, shuffle=False)
    model.eval()
    offset = 0
    with (out / "patdb_T.dat").open("w") as original_file, \
         (out / "patdb_CNN.dat").open("w") as reconstructed_file, \
         (out / "pattern_coordinates.csv").open("w", newline="") as coord_file:
        writer = csv.writer(coord_file)
        writer.writerow(["pattern_id", "source_index_0", "center_row_0", "center_col_0"])
        with torch.inference_mode():
            for xb, mb, yb in loader:
                hidden = mb[:, 0].numpy() == 0
                if not torch.all((mb == 0) | (mb == 1)):
                    raise ValueError("Non-binary mask.")
                if not torch.equal(xb[mb == 1], yb[mb == 1].float()):
                    raise ValueError("Known input pixels differ from the target.")
                output = model(xb.to(device), mb.to(device))
                channels = 4 if kind == "categorical" else 1
                if tuple(output.shape) != (len(xb), channels, k, k):
                    raise ValueError("Unexpected CNN output shape.")
                if not torch.isfinite(output).all():
                    raise ValueError("CNN produced non-finite values.")
                pred = (output.argmax(dim=1) if kind == "categorical"
                        else output[:, 0]).cpu().numpy()
                original = yb[:, 0].numpy().copy()
                batch_indices = indices[offset:offset + len(xb)]
                if kind == "continuous":
                    original = original.astype(np.float64)
                    pred = pred.astype(np.float64)
                    if min_val is not None:
                        original = original * (max_val - min_val) + min_val
                        pred = pred * (max_val - min_val) + min_val
                    if original_ti is not None:
                        # Recover exact source values rather than round-tripped float32 values.
                        original = np.stack([
                            original_ti[r-h:r+h+1, c-h:c+h+1]
                            for r, c in coordinates[batch_indices]
                        ]).astype(np.float64)
                reconstructed = original.copy()
                reconstructed[hidden] = pred[hidden]
                if not np.array_equal(original[~hidden], reconstructed[~hidden]):
                    raise ValueError("A known pixel was changed.")
                np.savetxt(original_file, original.reshape(len(xb), -1),
                           fmt=fmt, delimiter=" ")
                np.savetxt(reconstructed_file, reconstructed.reshape(len(xb), -1),
                           fmt=fmt, delimiter=" ")
                for pos, idx in enumerate(batch_indices, start=offset + 1):
                    r, c = coordinates[idx]
                    writer.writerow([pos, int(idx), int(r), int(c)])
                offset += len(xb)
    assert offset == len(indices)
    metadata = {
        "purpose": purpose, "data_type": kind, "template_size": int(k),
        "n_patterns": offset, "pixels_per_pattern": int(k * k),
        "flattening": "row-major (C)", "coordinate_base": 0,
        "value_scale": ("class_codes_0_to_3" if kind == "categorical" else
                        "original" if min_val is not None else "as_supplied"),
        "min_val": None if min_val is None else float(min_val),
        "max_val": None if max_val is None else float(max_val),
        "patpercent_applied": False,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Step 7: exported {offset} paired patterns to {out}.")
    return metadata
