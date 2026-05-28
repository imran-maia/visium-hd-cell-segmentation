# visium-hd-cell-segmentation

Pseudo-cell reconstruction and unsupervised clustering of **Visium HD** spatial transcriptomics data using [bin2cell](https://github.com/theislab/bin2cell) and Leiden graph clustering.

---

## Biological question

Visium HD captures gene expression at 2 µm resolution — finer than a single cell.  
This pipeline addresses the challenge of **reconstructing biologically meaningful cell-level units** from sub-cellular bins, enabling downstream analysis comparable to scRNA-seq.

Applied here to a **human colorectal cancer** dataset to characterise the spatial organisation of the tumour microenvironment.

---

## Workflow

```
Raw Visium HD (2 µm bins)
        │
        ▼
① Off-tissue bin removal (H&E tissue mask, Otsu thresholding)
        │
        ▼
② Per-bin QC (UMI / gene count filters)
        │
        ▼
③ StarDist nuclei segmentation — H&E image       ┐
④ StarDist nuclei segmentation — GEX image       ┘ dual-modality
        │
        ▼
⑤ Label expansion: nucleus → whole-cell footprint (~4 µm)
        │
        ▼
⑥ Joint label merge (H&E primary + GEX secondary)
        │
        ▼
⑦ Bin → pseudo-cell aggregation
        │
        ▼
⑧ Multi-sample merge + Harmony batch correction
        │
        ▼
⑨ PCA → kNN graph → Leiden clustering (6 resolutions)
        │
        ▼
  Spatial + UMAP cluster visualisations
```

### Why dual-modality segmentation?

| Modality | Basis | Strength |
|----------|-------|----------|
| H&E | Morphology | Accurate nucleus shape; works for all cell types |
| GEX | UMI counts | Recovers cells with weak H&E staining (e.g. immune cells) |

Combining both maximises cell recovery while minimising false positives.

---

## Repository structure

```
visium-hd-cell-segmentation/
├── notebooks/
│   ├── 01_bin2cell_single_sample.ipynb   ← segmentation: one sample (exploration)
│   ├── 02_clustering_single_sample.ipynb ← clustering: one sample (no batch correction)
│   ├── 03_bin2cell_multi_sample.ipynb    ← segmentation: all samples in batch
│   └── 04_clustering_multi_sample.ipynb  ← merge + Harmony + Leiden (main result)
├── src/
│   ├── qc.py                             ← tissue masking, QC metrics, plots
│   ├── bin2cell_utils.py                 ← segmentation + aggregation
│   └── clustering.py                     ← normalisation, PCA, Harmony, Leiden
├── configs/
│   └── default.yaml                      ← all parameters in one place
├── data/
│   └── download.sh                       ← download 10x public dataset
├── results/                              ← figures + .h5ad outputs (git-ignored)
├── environment.yml
└── README.md
```

### Why 4 notebooks?

| Notebook | Purpose |
|----------|---------|
| 01 | Validate the bin2cell pipeline in full detail on one sample |
| 02 | Validate clustering on one sample — tune resolution before scaling |
| 03 | Scale validated pipeline to all samples in batch |
| 04 | Merge, batch-correct, cluster — the main biological result |

Notebooks 01 and 02 feed into 03 and 04. The split means you can re-run clustering (fast) without re-running segmentation (slow).

---

## Quickstart

### 1. Install dependencies

```bash
conda env create -f environment.yml
conda activate visium-hd
```

### 2. Download public dataset

```bash
bash data/download.sh
```

This downloads the **10x Genomics Human Colorectal Cancer** Visium HD dataset (~4 GB).

### 3. Configure

Edit `configs/default.yaml` — set `sample_ids` and adjust QC / clustering parameters as needed.

### 4. Run notebooks

```bash
cd notebooks
jupyter lab
```

Run **01** then **02** in order.

---

## Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mpp` | 0.3 | Microns per pixel for H&E rescaling. Lower = higher resolution. |
| `he_prob_thresh` | 0.01 | StarDist H&E sensitivity. Lower = more nuclei detected. |
| `max_bin_distance` | 2 | Label expansion radius (2 bins × 2 µm ≈ 4 µm). |
| `n_top_genes` | 4000 | HVGs for PCA. |
| `n_pcs` | 15 | PCs for kNN graph. |
| `n_neighbors` | 50 | kNN graph neighbours. |
| `resolutions` | 0.1–0.6 | Leiden resolution sweep. |

All parameters live in `configs/default.yaml` — no need to edit the notebooks or source code.

---

## Results

Pre-generated figures are available in `results/figures/`:

- **QC distributions**: UMI / gene count densities and MT% scatter per sample
- **Tissue mask overlays**: on/off-tissue bin annotation
- **StarDist label views**: H&E, GEX, joint labels on representative regions
- **UMAP**: coloured by sample and each Leiden resolution
- **Spatial cluster maps**: Leiden labels projected onto the tissue section per sample

---

## Dependencies

| Package | Role |
|---------|------|
| [bin2cell](https://github.com/theislab/bin2cell) | Bin → pseudo-cell reconstruction |
| [scanpy](https://scanpy.readthedocs.io) | scRNA-seq analysis framework |
| [squidpy](https://squidpy.readthedocs.io) | Spatial transcriptomics tools |
| [stardist](https://github.com/stardist/stardist) | Deep learning nuclei segmentation |
| [harmonypy](https://github.com/slowkow/harmonypy) | Batch correction |
| [spatialdata](https://spatialdata.scverse.org) | Spatial data framework |

---

## Notes

- Raw data for this repo uses the **10x Genomics public Human Colorectal Cancer** Visium HD dataset.  
- The same pipeline was applied to proprietary patient cohort data (Institut Curie); code is available upon request under NDA.
- StarDist segmentation is computationally intensive; a GPU is recommended for large samples.

---

## References

- Kleshchevnikov et al. (2024). *bin2cell: from Visium HD to single cell resolution.* [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.06.19.599767)
- Schmidt et al. (2018). *Cell Detection with Star-convex Polygons.* MICCAI.
- Wolf et al. (2018). *SCANPY: large-scale single-cell gene expression data analysis.* Genome Biology.
