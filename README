Anomaly Detection in Continous Biomanufacturing

This repository is part of the paper: 'Quantum enhanced ensemble GANs for anomaly detection in conitnous Biomanufacturing' DOI: xxxxxxxxxxxxxxx

This paper implements an anomaly detection pipeline using ensembles of Generative Adversarial Networks (GANs) for time series data.

## Data overview

Data.zip contains the benchmark dataset of the continous manuifacturing process of Lovastatin, generated using KT Biologics-1
  Files marked as 'OMM_N' correspond to normal operations (1000 files)
  Files named as 'OMM_F' correspond to operations with introduction of sudden faults (100 files)

## Code overview

The code contained in this repository contains scripts and notebooks that do the following:

- **Preprocessing:** Raw Excel data is normalized and saved as NumPy arrays for further processing.
- **GAN Training:** An ensemble of GAN models is trained on the processed data. Discriminator scores for normal and anomalous data are saved for analysis.
- **Bootstrap Analysis:** The saved discriminator scores are used to perform bootstrap-based statistical analysis, including ROC curve and AUC calculation.

## Installation

1. Clone this repository

2. (Recommended) Create and activate a Python virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

3. Navigate to the project directory:

```bash
cd gan-anomaly-detection
```

4. Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

First, create an empty `data` folder, and place the Excel files under `data/raw`. Then run the notebooks in the following order:

1. **preprocessing.ipynb**  
   Preprocess raw data from `data/raw` and save normalized arrays to `data/processed`.

2. **train_gans.ipynb**  
   Train an ensemble of GANs on the processed data. This notebook saves discriminator scores for both normal and anomalous data to `data/results`.

3. **bootstrap_analysis.ipynb**  
   Load the saved discriminator scores from `data/results` and perform bootstrap analysis to evaluate anomaly detection performance.

## Contact

For access to the simulated quantum distribution or the real quantum distribution used in our work: please contact wclements@orcacomputing.com
