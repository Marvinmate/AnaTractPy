"""NeuroLines io operations."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def write_multiqc_table(directory: Path, identifier: str, title: str,
                        frame: pd.DataFrame) -> None:
    rows = json.loads(frame.to_json(orient="records", double_precision=15))
    if not rows:
        rows = [{"status": "No data"}]
    payload = {
        "id": identifier,
        "section_name": title,
        "plot_type": "table",
        "pconfig": {"id": f"{identifier}_table"},
        "data": {f"row_{index:05d}": row for index, row in enumerate(rows)},
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{identifier}_mqc.json").write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_numeric_matrix(path: Path, *, csv_text=False):
    """Read NPY or text without imposing a domain's dimensionality policy."""
    import numpy as np
    try:
        matrix = np.load(path, allow_pickle=False)
    except Exception:
        first = next((line.strip() for line in path.read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#")), "") if csv_text else ""
        matrix = np.loadtxt(path, delimiter="," if "," in first else None)
    matrix = np.asarray(matrix, dtype=float)
    return np.atleast_2d(matrix) if matrix.ndim == 1 else matrix


def read_json(path):
    """Read a required JSON document; missing/malformed inputs remain errors."""
    return json.loads(Path(path).read_text())


def read_tsv_records(path, *, encoding="utf-8"):
    """Read string records; domain header/label checks belong to the caller."""
    with Path(path).open("r", encoding=encoding, newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter="\t")]


def streamline_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "cyan_magenta", ["#00E5D8", "#5DA5A4", "#8C6A9E", "#C0519B", "#FF006E"])


def save_labeled_heatmap(path, values, rows, columns, title, colorbar, *,
                         figsize, cmap=None, vmin=None, x_fontsize=None, y_fontsize=None):
    """Shared rendering only; callers retain anatomical ordering and transforms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=vmin)
    fig.colorbar(image, ax=ax, label=colorbar)
    ax.set_yticks(range(len(rows)), rows, fontsize=y_fontsize)
    ax.set_xticks(range(len(columns)), columns, rotation=90, fontsize=x_fontsize)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def manifest_inputs(args):
    """Bound worker argv size without changing the historical list interface."""
    path = getattr(args, "input_manifest", None)
    if not path:
        return args.input or []
    if args.input:
        raise ValueError("Supply --input or --input-manifest, never both")
    values = read_json(path)
    if not isinstance(values, list) or not values or any(not isinstance(value, str) for value in values):
        raise ValueError("Input manifest must contain a non-empty JSON list of strings")
    return values
