"""
Quality Control utilities for Visium HD data.

Includes:
- Tissue mask annotation (remove off-tissue bins)
- Per-bin QC metrics and filtering
- QC distribution plots
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import scanpy as sc
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects


# ---------------------------------------------------------------------------
# TISSUE MASK
# ---------------------------------------------------------------------------

def annotate_bins_on_tissue(
    adata,
    sample_name: str = None,
    coords_key: str = "spatial",
    white_thresh: float = None,
    mask_invert: bool = False,
    hole_area: int = 5000,
    obj_min_size: int = 100,
    plot_overlay: bool = True,
    save_dir: str = None,
) -> np.ndarray:
    """
    Annotate adata.obs['on_tissue'] by comparing bin coordinates against
    a tissue mask derived from the H&E hires image.

    Strategy: pixels darker than a threshold belong to tissue (H&E staining).
    Otsu thresholding is used by default; pass ``white_thresh`` to override.

    Parameters
    ----------
    adata : AnnData
        Visium HD AnnData with ``adata.uns['spatial']`` populated.
    sample_name : str, optional
        Key in ``adata.uns['spatial']``. Inferred automatically if None.
    coords_key : str
        Key in ``adata.obsm`` holding (x, y) pixel coordinates.
    white_thresh : float, optional
        Manual intensity threshold (0–255 scale). None → Otsu auto.
    mask_invert : bool
        Invert the tissue mask (use if tissue is lighter than background).
    hole_area : int
        Maximum area (px²) of holes to fill inside the tissue mask.
    obj_min_size : int
        Minimum object size (px²) to keep in the tissue mask.
    plot_overlay : bool
        Display overlay of on/off-tissue bins on the H&E image.
    save_dir : str, optional
        Directory to save the overlay plot. None → do not save.

    Returns
    -------
    bins_in_tissue : np.ndarray of bool
        Boolean array (length n_obs) indicating which bins are on tissue.
    """
    if sample_name is None:
        sample_name = list(adata.uns["spatial"].keys())[0]

    sp = adata.uns["spatial"][sample_name]
    img_rgb = sp["images"]["hires"]
    scalef = sp["scalefactors"].get("tissue_hires_scalef", 1.0)
    H, W, _ = img_rgb.shape
    gray = img_rgb.mean(axis=2)

    # --- threshold ---
    img_max = float(img_rgb.max())
    if white_thresh is None:
        thr = threshold_otsu(gray)
    else:
        thr = float(white_thresh)
        if img_max <= 1.5 and thr > 1.5:   # convert 0-255 thresh to 0-1 scale
            thr /= 255.0

    mask = gray < thr   # True = tissue (darker pixels)
    if mask_invert:
        mask = ~mask

    mask = remove_small_holes(mask, area_threshold=hole_area)
    mask = remove_small_objects(mask, min_size=obj_min_size)

    # --- map coordinates to pixel space ---
    coords = adata.obsm[coords_key].copy()
    max_x, max_y = coords[:, 0].max(), coords[:, 1].max()

    if (max_x <= W) and (max_y <= H):
        coords_px = coords
    elif (max_x * scalef <= W) and (max_y * scalef <= H):
        coords_px = coords * scalef
    else:
        s_auto = min(W / (max_x + 1e-9), H / (max_y + 1e-9))
        coords_px = coords * s_auto

    xs_px = np.clip(np.round(coords_px[:, 0]).astype(int), 0, W - 1)
    ys_px = np.clip(np.round(coords_px[:, 1]).astype(int), 0, H - 1)

    bins_in_tissue = mask[ys_px, xs_px]
    adata.obs["on_tissue"] = bins_in_tissue.astype(int)

    n_true = int(bins_in_tissue.sum())
    print(
        f"[on_tissue] {n_true:,} / {len(bins_in_tissue):,} bins on tissue "
        f"({100 * n_true / len(bins_in_tissue):.1f}%)"
    )

    # --- optional overlay plot ---
    if plot_overlay or save_dir:
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(img_rgb)
        ax.scatter(xs_px[~bins_in_tissue], ys_px[~bins_in_tissue],
                   color="red",  s=1, label="off-tissue", alpha=0.7)
        ax.scatter(xs_px[bins_in_tissue],  ys_px[bins_in_tissue],
                   color="lime", s=1, label="on-tissue",  alpha=0.7)
        ax.legend(markerscale=10)
        ax.set_title(f"{sample_name}: Tissue mask overlay")
        ax.axis("off")
        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out = os.path.join(save_dir, f"{sample_name}_tissue_mask.png")
            fig.savefig(out, dpi=200, bbox_inches="tight")
            print(f"Saved: {out}")

        if plot_overlay:
            plt.show()
        else:
            plt.close()

    return bins_in_tissue


# ---------------------------------------------------------------------------
# QC FILTERING
# ---------------------------------------------------------------------------

def filter_bins(
    adata,
    min_counts: int = 1,
    min_genes: int = 3,
    max_pct_mito: float = None,
    verbose: bool = True,
) -> sc.AnnData:
    """
    Filter low-quality bins from a Visium HD AnnData object.

    Computes QC metrics (total counts, n_genes, % mitochondrial) if not
    already present, then applies the requested thresholds.

    Parameters
    ----------
    adata : AnnData
    min_counts : int
        Minimum UMI counts per bin. Default 1 (2 µm bins have low counts).
    min_genes : int
        Minimum number of detected genes per bin.
    max_pct_mito : float, optional
        Maximum mitochondrial percentage (0–100). None → skip MT filter.
    verbose : bool
        Print a filtering summary.

    Returns
    -------
    adata : AnnData
        Filtered copy.
    """
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, log1p=False)

    n_start = adata.n_obs
    summary = {}

    if max_pct_mito is not None:
        n_before = adata.n_obs
        adata = adata[adata.obs["pct_counts_mt"] < max_pct_mito].copy()
        summary["mt_filter"] = n_before - adata.n_obs

    n_before = adata.n_obs
    sc.pp.filter_cells(adata, min_counts=min_counts)
    summary["umi_filter"] = n_before - adata.n_obs

    n_before = adata.n_obs
    sc.pp.filter_cells(adata, min_genes=min_genes)
    summary["gene_filter"] = n_before - adata.n_obs

    total_filtered = n_start - adata.n_obs

    if verbose:
        print("\n=== QC Filtering Summary ===")
        if max_pct_mito is not None:
            print(f"  MT% filter (>{max_pct_mito}%)  : {summary['mt_filter']:>8,} bins removed")
        print(f"  UMI filter (<{min_counts})       : {summary['umi_filter']:>8,} bins removed")
        print(f"  Gene filter (<{min_genes})      : {summary['gene_filter']:>8,} bins removed")
        print(f"  {'─'*35}")
        print(
            f"  Total removed              : {total_filtered:>8,} / {n_start:,} "
            f"({100 * total_filtered / n_start:.1f}%)"
        )
        print(f"  Remaining bins             : {adata.n_obs:>8,}\n")

    return adata


# ---------------------------------------------------------------------------
# QC PLOTS
# ---------------------------------------------------------------------------

def plot_qc_distributions(
    adata,
    sample_name: str = "sample",
    min_counts: int = 1,
    min_genes: int = 3,
    max_pct_mito: float = 20.0,
    save_dir: str = None,
) -> None:
    """
    Plot three standard QC distributions for a Visium HD sample:
      1. Density of log10(UMI counts per bin + 1)
      2. Density of log10(gene counts per bin + 1)
      3. Scatter: MT% vs log10(UMI counts)

    Parameters
    ----------
    adata : AnnData
    sample_name : str
        Used in plot titles and file names.
    min_counts, min_genes, max_pct_mito : numeric
        Threshold values displayed as dashed red lines.
    save_dir : str, optional
        Directory for saved figures. None → do not save.
    """
    if "total_counts" not in adata.obs.columns:
        adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, log1p=False)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    # 1. UMI density
    fig, ax = plt.subplots(figsize=(5, 5))
    np.log10(adata.obs.total_counts + 1).plot(
        kind="density", color="steelblue",
        title=f"{sample_name}: UMI counts per bin", ax=ax
    )
    ax.axvline(np.log10(min_counts + 1), color="red", linestyle="--")
    ax.set_xlabel("log₁₀(UMI counts + 1)")
    ax.legend(handles=[mlines.Line2D([], [], color="red", linestyle="--",
                                     label=f"min = {min_counts}")], loc="upper right")
    plt.tight_layout()
    if save_dir:
        fig.savefig(os.path.join(save_dir, f"{sample_name}_umi_density.png"),
                    dpi=200, bbox_inches="tight")
    plt.show()

    # 2. Gene density
    fig, ax = plt.subplots(figsize=(5, 5))
    np.log10(adata.obs.n_genes_by_counts + 1).plot(
        kind="density", color="steelblue",
        title=f"{sample_name}: Gene counts per bin", ax=ax
    )
    ax.axvline(np.log10(min_genes + 1), color="red", linestyle="--")
    ax.set_xlabel("log₁₀(gene counts + 1)")
    ax.legend(handles=[mlines.Line2D([], [], color="red", linestyle="--",
                                     label=f"min = {min_genes}")], loc="upper right")
    plt.tight_layout()
    if save_dir:
        fig.savefig(os.path.join(save_dir, f"{sample_name}_gene_density.png"),
                    dpi=200, bbox_inches="tight")
    plt.show()

    # 3. MT% scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.log10(adata.obs.total_counts + 1)
    ax.scatter(x, adata.obs.pct_counts_mt, alpha=0.4, color="gray", s=3)
    ax.axhline(max_pct_mito, color="red", linestyle="--")
    ax.set_title(f"{sample_name}: MT% vs UMI counts")
    ax.set_xlabel("log₁₀(UMI counts + 1)")
    ax.set_ylabel("% Mitochondrial genes")
    ax.legend(handles=[mlines.Line2D([], [], color="red", linestyle="--",
                                     label=f"max MT = {max_pct_mito}%")], loc="upper right")
    plt.tight_layout()
    if save_dir:
        fig.savefig(os.path.join(save_dir, f"{sample_name}_mt_scatter.png"),
                    dpi=200, bbox_inches="tight")
    plt.show()
