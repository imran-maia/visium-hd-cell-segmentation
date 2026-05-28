"""
Bin2Cell: pseudo-cell reconstruction from Visium HD 2 µm bins.

Wraps the bin2cell library to perform:
  1. H&E image rescaling (mpp-based)
  2. Destriping (UMI count adjustment)
  3. StarDist nuclei segmentation (H&E and GEX modalities)
  4. Label expansion to whole-cell footprints
  5. Joint label merging (H&E primary + GEX secondary)
  6. Bin-to-cell aggregation → pseudo-cell AnnData
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import scanpy as sc
import bin2cell as b2c


# ---------------------------------------------------------------------------
# SEGMENTATION
# ---------------------------------------------------------------------------

def run_stardist_he(
    adata,
    sample_name: str,
    stardist_dir: str,
    mpp: float = 0.3,
    prob_thresh: float = 0.01,
) -> None:
    """
    Run StarDist nuclei segmentation on the rescaled H&E image.

    Saves the label mask to ``{stardist_dir}/{sample_name}_he.npz``.

    Parameters
    ----------
    adata : AnnData
        Visium HD AnnData (bins already QC-filtered).
    sample_name : str
        Sample identifier; used for file names.
    stardist_dir : str
        Directory to store intermediate StarDist files.
    mpp : float
        Microns per pixel for H&E image rescaling.
        Lower = higher resolution (0.3 µm recommended for Visium HD).
    prob_thresh : float
        StarDist probability threshold.
        Lower → more nuclei detected (including weaker ones).
    """
    os.makedirs(stardist_dir, exist_ok=True)
    he_tiff = os.path.join(stardist_dir, f"{sample_name}_he.tiff")
    he_npz  = os.path.join(stardist_dir, f"{sample_name}_he.npz")

    print(f"[{sample_name}] Rescaling H&E image (mpp={mpp})...")
    b2c.scaled_he_image(adata, mpp=mpp, save_path=he_tiff)

    print(f"[{sample_name}] Applying destripe correction...")
    b2c.destripe(adata)

    print(f"[{sample_name}] Running StarDist on H&E image...")
    b2c.stardist(
        image_path=he_tiff,
        labels_npz_path=he_npz,
        stardist_model="2D_versatile_he",
        prob_thresh=prob_thresh,
    )

    print(f"[{sample_name}] Inserting H&E labels into AnnData...")
    b2c.insert_labels(
        adata,
        labels_npz_path=he_npz,
        basis="spatial",
        spatial_key="spatial_cropped_150_buffer",
        mpp=mpp,
        labels_key="labels_he",
    )


def run_stardist_gex(
    adata,
    sample_name: str,
    stardist_dir: str,
    mpp: float = 0.3,
    prob_thresh: float = 0.5,
    nms_thresh: float = 0.5,
    sigma: int = 5,
) -> None:
    """
    Run StarDist segmentation on the gene-expression (GEX) image.

    The GEX image is constructed from adjusted UMI counts per bin —
    bright pixels correspond to high UMI regions. Uses the fluorescence
    StarDist model (``2D_versatile_fluo``).

    Parameters
    ----------
    adata : AnnData
    sample_name : str
    stardist_dir : str
    mpp : float
    prob_thresh : float
        Higher → only confident nuclei kept.
    nms_thresh : float
        Non-maximum suppression threshold.
    sigma : int
        Gaussian smoothing sigma for GEX image construction.
    """
    gex_tiff = os.path.join(stardist_dir, f"{sample_name}_gex.tiff")
    gex_npz  = os.path.join(stardist_dir, f"{sample_name}_gex.npz")

    print(f"[{sample_name}] Building GEX image from adjusted UMI counts...")
    b2c.grid_image(
        adata, "n_counts_adjusted",
        mpp=mpp, sigma=sigma,
        save_path=gex_tiff,
    )

    print(f"[{sample_name}] Running StarDist on GEX image...")
    b2c.stardist(
        image_path=gex_tiff,
        labels_npz_path=gex_npz,
        stardist_model="2D_versatile_fluo",
        prob_thresh=prob_thresh,
        nms_thresh=nms_thresh,
    )

    print(f"[{sample_name}] Inserting GEX labels into AnnData...")
    b2c.insert_labels(
        adata,
        labels_npz_path=gex_npz,
        basis="array",
        mpp=mpp,
        labels_key="labels_gex",
    )


# ---------------------------------------------------------------------------
# LABEL EXPANSION + MERGING
# ---------------------------------------------------------------------------

def expand_and_merge_labels(
    adata,
    sample_name: str,
    max_bin_distance: int = 2,
) -> None:
    """
    Expand nucleus labels to whole-cell footprints, then merge H&E and GEX labels.

    The joint label strategy:
    - Primary labels: H&E-expanded (more accurate nucleus shape)
    - Secondary labels: GEX-based (fills gaps missed by H&E segmentation)

    Adds to ``adata.obs``:
    - ``labels_he_expanded``
    - ``labels_joint``
    - ``labels_joint_source`` ("primary" or "secondary")

    Parameters
    ----------
    adata : AnnData
    sample_name : str
    max_bin_distance : int
        Maximum number of 2 µm bins to expand nucleus labels outward.
        2 bins ≈ 4 µm (reasonable for a typical cell radius).
    """
    print(f"[{sample_name}] Expanding H&E labels (max_bin_distance={max_bin_distance})...")
    b2c.expand_labels(
        adata,
        labels_key="labels_he",
        expanded_labels_key="labels_he_expanded",
        max_bin_distance=max_bin_distance,
    )

    print(f"[{sample_name}] Merging H&E + GEX labels (salvage secondary)...")
    b2c.salvage_secondary_labels(
        adata,
        primary_label="labels_he_expanded",
        secondary_label="labels_gex",
        labels_key="labels_joint",
    )


# ---------------------------------------------------------------------------
# BIN → PSEUDO-CELL AGGREGATION
# ---------------------------------------------------------------------------

def aggregate_bins_to_cells(
    adata,
    sample_name: str,
    spatial_keys: list = None,
) -> sc.AnnData:
    """
    Aggregate 2 µm bins into pseudo-cells using the joint label assignment.

    Each unique label ID becomes one pseudo-cell; UMI counts within
    bins sharing the same label are summed.

    Parameters
    ----------
    adata : AnnData
        Bin-level AnnData with joint labels in ``adata.obs['labels_joint']``.
    sample_name : str
    spatial_keys : list of str, optional
        Spatial coordinate keys to transfer to the cell-level AnnData.

    Returns
    -------
    cdata : AnnData
        Cell-level AnnData.
    """
    if spatial_keys is None:
        spatial_keys = ["spatial", "spatial_cropped_150_buffer"]

    print(f"[{sample_name}] Aggregating bins → pseudo-cells...")
    cdata = b2c.bin_to_cell(adata, labels_key="labels_joint", spatial_keys=spatial_keys)

    n_primary   = (cdata.obs["labels_joint_source"] == "primary").sum()
    n_secondary = (cdata.obs["labels_joint_source"] == "secondary").sum()

    print(
        f"[{sample_name}] Pseudo-cells: {cdata.n_obs:,} total | "
        f"{n_primary:,} primary (H&E) | {n_secondary:,} secondary (GEX)"
    )
    return cdata


# ---------------------------------------------------------------------------
# VISUALISATION HELPERS
# ---------------------------------------------------------------------------

def plot_region(
    adata,
    sample_name: str,
    color: list,
    mpp: float = 0.3,
    row_range: tuple = (1900, 2000),
    col_range: tuple = (1400, 1500),
    save_dir: str = None,
    suffix: str = "region",
    alpha: float = 0.7,
    size: float = 0.5,
) -> None:
    """
    Plot a small spatial region of the sample for visual QC.

    Parameters
    ----------
    adata : AnnData
    sample_name : str
    color : list of str
        Observation columns to colour by (passed to ``sc.pl.spatial``).
    mpp : float
    row_range, col_range : tuple of (int, int)
        Array row / column bounds defining the crop region.
    save_dir : str, optional
    suffix : str
        Appended to the saved file name.
    """
    mask = (
        (adata.obs["array_row"] >= row_range[0]) &
        (adata.obs["array_row"] <= row_range[1]) &
        (adata.obs["array_col"] >= col_range[0]) &
        (adata.obs["array_col"] <= col_range[1])
    )
    bdata = adata[mask].copy()

    if save_dir:
        sc.settings.figdir = save_dir

    sc.pl.spatial(
        bdata,
        color=color,
        img_key=f"{mpp}_mpp_150_buffer",
        basis="spatial_cropped_150_buffer",
        alpha=alpha,
        size=size,
        save=f"_{sample_name}_{suffix}.png" if save_dir else None,
    )
    plt.close("all")
