"""
Clustering utilities for Visium HD pseudo-cell data.

Covers:
- Normalisation + log1p transform
- Highly variable gene selection
- PCA
- Neighbourhood graph + Leiden clustering (multiple resolutions)
- Spatial cluster plots per sample
"""

import os
import scanpy as sc
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------------------------

def normalize_and_select_hvgs(
    adata,
    target_sum: float = 1e4,
    n_top_genes: int = 4000,
    layer_raw: str = "counts",
) -> sc.AnnData:
    """
    Normalise counts, apply log1p, and select highly variable genes (HVGs).

    Stores raw counts in ``adata.layers['counts']`` before normalisation
    so they remain accessible downstream (e.g. for differential expression).

    Parameters
    ----------
    adata : AnnData
    target_sum : float
        Each cell is normalised to this total count before log transform.
    n_top_genes : int
        Number of HVGs to select via Seurat v3 dispersion method.
    layer_raw : str
        Layer name holding the raw integer counts.

    Returns
    -------
    adata : AnnData
        In-place modified (also returned for chaining).
    """
    if layer_raw not in adata.layers:
        adata.layers[layer_raw] = adata.X.copy()
        print(f"Raw counts saved to adata.layers['{layer_raw}']")

    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)

    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_top_genes,
        flavor="seurat_v3",
        layer=layer_raw,
    )

    n_hvg = adata.var["highly_variable"].sum()
    print(f"Selected {n_hvg:,} highly variable genes (requested {n_top_genes:,})")
    return adata


# ---------------------------------------------------------------------------
# DIMENSIONALITY REDUCTION
# ---------------------------------------------------------------------------

def run_pca(
    adata,
    n_comps: int = 50,
    use_highly_variable: bool = True,
    random_state: int = 0,
) -> sc.AnnData:
    """
    Run PCA on the normalised expression matrix.

    Parameters
    ----------
    adata : AnnData
        Must have been log-normalised first.
    n_comps : int
        Number of principal components to compute.
    use_highly_variable : bool
        Restrict PCA to HVGs if True.
    random_state : int
        For reproducibility.

    Returns
    -------
    adata : AnnData
    """
    sc.tl.pca(
        adata,
        n_comps=n_comps,
        use_highly_variable=use_highly_variable,
        zero_center=False,   # memory-efficient for sparse matrices
        random_state=random_state,
    )
    print(f"PCA complete: {n_comps} components, HVG-only={use_highly_variable}")
    return adata


# ---------------------------------------------------------------------------
# BATCH CORRECTION
# ---------------------------------------------------------------------------

def run_harmony(adata, batch_key: str = "sample") -> sc.AnnData:
    """
    Run Harmony batch correction on the PCA embedding.

    Corrects for sample-level batch effects while preserving
    biological variation. Stores the corrected embedding in
    ``adata.obsm['X_pca_harmony']``.

    Parameters
    ----------
    adata : AnnData
        Must have ``adata.obsm['X_pca']`` populated.
    batch_key : str
        Column in ``adata.obs`` defining batches (e.g. "sample").

    Returns
    -------
    adata : AnnData
    """
    try:
        import harmonypy
    except ImportError:
        raise ImportError("Install harmonypy: pip install harmonypy")

    sc.external.pp.harmony_integrate(adata, key=batch_key)
    print(f"Harmony integration complete (batch_key='{batch_key}')")
    return adata


# ---------------------------------------------------------------------------
# NEIGHBOURHOOD GRAPH + LEIDEN CLUSTERING
# ---------------------------------------------------------------------------

def build_graph_and_cluster(
    adata,
    resolutions: list,
    n_neighbors: int = 50,
    n_pcs: int = 15,
    use_rep: str = "X_pca_harmony",
    random_state: int = 0,
) -> sc.AnnData:
    """
    Compute a k-nearest-neighbour graph and run Leiden clustering at
    multiple resolutions.

    Cluster labels are stored in ``adata.obs[f'leiden_res_{res}']`` for
    each resolution value.

    Parameters
    ----------
    adata : AnnData
    resolutions : list of float
        Leiden resolution values to sweep (e.g. [0.1, 0.2, 0.3, 0.5]).
        Lower → fewer, larger clusters.
    n_neighbors : int
        Number of neighbours for the kNN graph.
    n_pcs : int
        Number of PCs to use.
    use_rep : str
        Embedding to use (``"X_pca_harmony"`` after batch correction,
        ``"X_pca"`` without).
    random_state : int

    Returns
    -------
    adata : AnnData
    """
    print(f"Building kNN graph (n_neighbors={n_neighbors}, n_pcs={n_pcs}, rep='{use_rep}')...")
    sc.pp.neighbors(
        adata,
        n_neighbors=n_neighbors,
        n_pcs=n_pcs,
        use_rep=use_rep,
        random_state=random_state,
    )

    for res in resolutions:
        key = f"leiden_res_{res}"
        sc.tl.leiden(adata, resolution=res, key_added=key, random_state=random_state)
        n_clusters = adata.obs[key].nunique()
        print(f"  Leiden res={res:.2f} → {n_clusters} clusters")

    return adata


# ---------------------------------------------------------------------------
# VISUALISATION
# ---------------------------------------------------------------------------

def plot_spatial_clusters(
    adata_merged,
    sample_ids: list,
    resolutions: list,
    save_dir: str,
    size: float = 1.0,
    alpha: float = 0.8,
) -> None:
    """
    Save a spatial scatter plot of Leiden clusters for each sample
    at each resolution.

    Parameters
    ----------
    adata_merged : AnnData
        Merged pseudo-cell AnnData with 'sample' in obs and
        leiden_res_* columns.
    sample_ids : list of str
    resolutions : list of float
    save_dir : str
        Directory for output PDFs.
    size, alpha : float
        Point size and transparency for the scatter.
    """
    import squidpy as sq

    os.makedirs(save_dir, exist_ok=True)
    sc.settings.figdir = save_dir

    for sample in sample_ids:
        adata = adata_merged[adata_merged.obs["sample"] == sample].copy()
        print(f"Plotting spatial clusters for {sample}...")

        for res in resolutions:
            color_key = f"leiden_res_{res}"
            sq.pl.spatial_scatter(
                adata,
                color=color_key,
                size=size,
                alpha=alpha,
                title=f"{sample} — Leiden res={res}",
                save=f"{sample}_leiden_res_{int(res * 10)}.pdf",
            )
            plt.close("all")

    print(f"Spatial cluster plots saved to: {save_dir}")


def plot_umap(
    adata,
    color_keys: list,
    save_dir: str = None,
    random_state: int = 0,
) -> None:
    """
    Compute and plot UMAP coloured by the specified keys.

    Parameters
    ----------
    adata : AnnData
        Must have a neighbourhood graph computed.
    color_keys : list of str
        Observation columns to colour (e.g. leiden labels, 'sample').
    save_dir : str, optional
    random_state : int
    """
    sc.tl.umap(adata, random_state=random_state)

    if save_dir:
        sc.settings.figdir = save_dir

    sc.pl.umap(
        adata,
        color=color_keys,
        save="_umap.png" if save_dir else None,
    )
