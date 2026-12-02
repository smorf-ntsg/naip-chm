# NAIP-CHM: A 0.6-meter Resolution Canopy Height Model for the Contiguous United States

## Overview

This repository contains the source code, trained model weights, and inference tools for **NAIP-CHM**, a project that generates a 0.6-meter resolution canopy height and structure model (CHM) for the contiguous United States using National Agriculture Imagery Program (NAIP) aerial imagery.

**Explore and download canopy height for every NAIP year (2007-2025) in the NAIP-CHM Explorer:**
https://data.ntsg.umt.edu/naip-chm-v1/browse/

The product described in the paper is also available as a Google Earth Engine App:
https://naip-chm.projects.earthengine.app/view/naip-chm-a-conus-structure-model

The repository provides:
*   **Inference Pipeline:** Tools to generate canopy height models from NAIP DOQQs using a pre-trained U-Net model.
*   **Training Code:** Scripts to train the model on new data.
*   **Pre-trained Model:** Model weights used to generate the CONUS-wide dataset.
*   **Conditioning Data:** Static environmental raster data required for model inference.

## Example: Input (NAIP) & Output (CHM)

![NAIP CHM Example](naip_chm_example.png)

## Model Architecture

![Model Architecture](naip-chm-architecture.png)

The NAIP-CHM model utilizes a U-Net architecture with approximately 22 million parameters, enhanced with attention mechanisms and multi-stage FiLM conditioning to integrate auxiliary environmental features. It processes 4-band NAIP imagery through an encoder-decoder structure while simultaneously processing environmental data (climate, soil, elevation) in a separate pathway. This design allows the model to effectively combine high-resolution visual data with broad-scale environmental context to generate precise canopy height estimations.

## Data Access

There are two archives of canopy height rasters, with different licenses. The license goes with the archive a file is taken from.

| | NAIP-CHM v1 archive | Paper dataset |
|---|---|---|
| Coverage | Contiguous US, every NAIP year 2007-2025 | Contiguous US, mostly 2022 and 2023 |
| Size | About 1.85 million rasters, 245 TB | 24.82 TB |
| Status | Growing: new NAIP years are added | Frozen: the snapshot described in the paper |
| License | CC BY 4.0 | MIT |
| Address | https://data.ntsg.umt.edu/ | https://rangeland.ntsg.umt.edu/data/naip-chm/ |

### 1. NAIP-CHM v1 Archive (all years)
Made with the model in this repository. Cloud-Optimized GeoTIFFs with a STAC catalog, readable in place from Python, R, GDAL, QGIS and ArcGIS Pro.

*   **Explorer:** https://data.ntsg.umt.edu/naip-chm-v1/browse/
*   **Dataset page (catalog, code examples):** https://data.ntsg.umt.edu/stac/#/naip-chm-v1
*   **Documentation:** https://data.ntsg.umt.edu/naip-chm-v1/README.txt
*   **License:** CC BY 4.0, https://data.ntsg.umt.edu/naip-chm-v1/LICENSE.txt

### 2. Paper Dataset (CONUS-wide CHM Product)
This repository supports the generation of a CONUS-wide Canopy Height Model dataset (24.82 TB), the dataset described in the paper. License: MIT.

**Google Earth Engine:**
*   **Earth Engine Asset:** The dataset is available as an Earth Engine asset: `projects/naip-chm/assets/conus-structure-model`

**Direct Download (Free):**
The entire dataset is available for free download via HTTP.
*   **URL:** https://rangeland.ntsg.umt.edu/data/naip-chm/
*   **Documentation:** https://rangeland.ntsg.umt.edu/data/naip-chm/README

**Google Cloud Storage:**
Users working with the data in Google Cloud can also access the data via the requester pay bucket (`gs://naip-chm-assets`).
For detailed information, please refer to: `gs://naip-chm-assets/README`

### 3. Inference Assets
This repository includes the model weights, but static conditioning rasters must be downloaded separately to support local inference.

*   **Model Weights:** Located at `model/model_20251016.pt`
*   **Static Conditioning Rasters:** To support local inference, download the required environmental raster data by running:
    ```bash
    python scripts/download_conditioning_data.py
    ```
    This script will download the files to `data/conditioning_data/` and optionally download a sample NAIP DOQQ for testing.

### 4. Training Dataset
The training dataset is not included in this repository due to its size. It contains over 22 million image pairs.
You can download the training data from the University of Montana Rangeland server:
*   **URL:** https://rangeland.ntsg.umt.edu/data/rap/chm-naip/
*   **License:** CC BY 4.0, with its own citation. See https://rangeland.ntsg.umt.edu/data/rap/chm-naip/README

## Installation

This codebase used **Python 3.11**.

1.  Ensure you have the repository files extracted to your local machine.

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

 ---

## Usage

### Google Colab (No-Code/Low-Code)
For users who prefer a no-code or low-code environment, we provide a Google Colab notebook to generate data:
*   **Notebook:** https://colab.research.google.com/github/smorf-ntsg/naip-chm/blob/main/notebooks/gee_inference_colab.ipynb

### Running Inference
You can run the model on a standard NAIP DOQQ (Digital Ortho Quarter Quad) using the `scripts/inference.py` script. If you downloaded the sample NAIP image using `scripts/download_conditioning_data.py`, it will be located in `data/naip_doqqs/`.

**Example Command:**
```bash
python scripts/inference.py \
  --naip-quad data/naip_doqqs/m_3812259_nw_10_060_20220519.tif \
  --output-dir output/ \
  --model-checkpoint model/model_20251016.pt \
  --config configs/config.yaml \
  --static-rasters-dir data/conditioning_data/
```

**Arguments:**
*   `--naip-quad`: Path to the input 4-band NAIP imagery (R, G, B, NIR).
*   `--output-dir`: Directory where the output CHM GeoTIFF and report will be saved.
*   `--model-checkpoint`: Path to the model weights.
*   `--config`: Path to the configuration YAML file.
*   `--static-rasters-dir`: Directory containing the environmental conditioning rasters.
*   `--chip-size`: (Optional) Processing chip size (default: 432).
*   `--chip-overlap`: (Optional) Overlap between chips (default: 0.2).

### Training the Model
To train the model, you first need to generate the metadata Parquet file which includes extracted environmental features.

1.  **Generate Metadata:**
    Run the metadata generation script using the downloaded training dataset CSV and the static conditioning rasters.
    ```bash
    python scripts/create_metadata_parquet.py \
      --csv_path data/training_dataset/files.csv \
      --elevation_path data/conditioning_data/elevation.tif \
      --pca_path data/conditioning_data/climate_pca.tif \
      --soil_pca_path data/conditioning_data/soil_pca.tif \
      --output_path data/training_metadata/metadata.parquet
    ```
    *Note: Ensure `files.csv` is available from the downloaded training dataset.*

2.  **Run Training:**
    Use the `scripts/train.py` script. Ensure you have updated `configs/config.yaml` to point to the generated `metadata.parquet` and other data paths.

    **Command:**
    ```bash
    python scripts/train.py \
      --config configs/config.yaml \
      --experiment_name my_experiment
    ```

**Distributed Training:**
The script supports Distributed Data Parallel (DDP) training. To run on multiple GPUs (e.g., 2 GPUs):
```bash
torchrun --nproc_per_node=2 scripts/train.py \
  --config configs/config.yaml \
  --experiment_name my_ddp_experiment
```

---

## Citation

If you use either dataset or the code in your research, please cite the following manuscript:

> Morford, S. L., Allred, B. W., Coons, S. P., Marcozzi, A. A., McCord, S. E., Smith, J.T., & Naugle, D. E. 2026. A 0.6-meter resolution canopy height model for the contiguous United States. Sci Data. doi: https://doi.org/10.1038/s41597-026-07549-w

The version-of-record repository for the manuscript can be found at Zenodo: https://doi.org/10.5281/zenodo.17664995

---

## License

*   **Code, model weights and conditioning rasters:** MIT License. See the [LICENSE](LICENSE) file for details.
*   **Paper dataset** (rangeland.ntsg.umt.edu, the Earth Engine asset and the Cloud Storage bucket): MIT License.
*   **NAIP-CHM v1 archive** (data.ntsg.umt.edu): Creative Commons Attribution 4.0 (CC BY 4.0). See https://data.ntsg.umt.edu/naip-chm-v1/LICENSE.txt. To give credit, cite the manuscript above.
*   **Training dataset** (rangeland.ntsg.umt.edu/data/rap/chm-naip): its own license, CC BY 4.0. See its [README](https://rangeland.ntsg.umt.edu/data/rap/chm-naip/README).
