#!/usr/bin/env bash
# ============================================================
# Download 10x Genomics public Visium HD dataset
# Human Colorectal Cancer — a relevant tumor-immune context
#
# Source: https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-of-human-crc
# ============================================================

set -euo pipefail

DATA_DIR="$(dirname "$0")/raw"
SAMPLE="human_colorectal_cancer"
SAMPLE_DIR="${DATA_DIR}/${SAMPLE}"

mkdir -p "${SAMPLE_DIR}/binned_outputs"
mkdir -p "${SAMPLE_DIR}/spatial"

echo "Downloading Visium HD Human Colorectal Cancer dataset..."
echo "Output directory: ${SAMPLE_DIR}"

BASE_URL="https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Human_Colon_Cancer"

# SpaceRanger outputs (feature-barcode matrix, spatial files)
wget -q --show-progress -O "${SAMPLE_DIR}/binned_outputs/square_002um.tar.gz" \
    "${BASE_URL}/Visium_HD_Human_Colon_Cancer_square_002um.tar.gz"

tar -xzf "${SAMPLE_DIR}/binned_outputs/square_002um.tar.gz" \
    -C "${SAMPLE_DIR}/binned_outputs/"

rm "${SAMPLE_DIR}/binned_outputs/square_002um.tar.gz"

# H&E image (TIF)
wget -q --show-progress -O "${SAMPLE_DIR}/spatial/${SAMPLE}.tiff" \
    "${BASE_URL}/Visium_HD_Human_Colon_Cancer_tissue_image.tif"

# Spatial metadata
wget -q --show-progress -O "${SAMPLE_DIR}/spatial/scalefactors_json.json" \
    "${BASE_URL}/Visium_HD_Human_Colon_Cancer_scalefactors_json.json"

wget -q --show-progress -O "${SAMPLE_DIR}/spatial/tissue_positions.parquet" \
    "${BASE_URL}/Visium_HD_Human_Colon_Cancer_tissue_positions.parquet"

echo ""
echo "Download complete."
echo ""
echo "Next: update configs/default.yaml"
echo "  sample_ids: [human_colorectal_cancer]"
echo "  data_dir: data/raw"
