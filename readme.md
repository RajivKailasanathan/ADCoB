# Anomaly Detection in Continuous Biomanufacturing

This repository is part of the paper:  
**_Quantum Enhanced Ensemble GANs for Anomaly Detection in Continuous Biomanufacturing_**  
DOI: `xxxxxxxxxxxxxxx`

## Contents

This repository contains:

1. **`Dataset.zip`**  
   The benchmark dataset of the continuous manufacturing process of Lovastatin, generated using KT Biologics-1.
   - Files marked as `OMM_N` correspond to normal operations (1000 files)
   - Files marked as `OMM_F` correspond to operations with sudden faults introduced (100 files)

2. **Code for the anomaly detection framework**
   - `utils.py`: Utility functions
   - `models.py`: Defines the training method, including the Wasserstein loss and gradient penalty
   - `gan.py`: Defines the GAN
   - `analysis_bootstrapped.ipynb`: Demonstrates the ensemble methodology for anomaly detection

## Quantum Distribution Access

For access to the simulated or real quantum distribution, please contact:  **wclements@orcacomputing.com**
