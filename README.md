# Towards Skin Cancer Self-Monitoring through an Optimized MobileNet with Coordinate Attention

Code for the paper presented at the **2022 25th Euromicro Conference on Digital System Design (DSD)**. DOI: [10.1109/DSD57027.2022.00087](https://doi.org/10.1109/DSD57027.2022.00087)

The goal is a melanoma classifier light enough to run locally on a smartphone, so that skin lesion images never have to leave the device. We simplify MobileNetV2 to less than half of its parameters and add a Coordinate Attention (CA) mechanism to make up for the information lost in the simplification.

## Main result

The simplified MobileNetV2 with Coordinate Attention reached the best accuracy with **under one million parameters**, 56% fewer than the original MobileNetV2.

Test results for melanoma vs. non-melanoma on HAM10000 (`results/metrics_test.csv`):

| Model | Name in the code | Accuracy | Sensitivity | Specificity | Precision | Parameters |
| --- | --- | --- | --- | --- | --- | --- |
| Original MobileNetV2 | `MbV2` | 78.57% | 83.33% | 74.59% | 73.28% | 2,226 k |
| MobileNetV2 + CA | `MbV2_CA` | 83.04% | 83.33% | 82.79% | 80.19% | 2,664 k |
| Simplified MobileNetV2 | `MbV2_Reduced` | 82.14% | 84.31% | 80.33% | 78.18% | 905 k |
| **Simplified MobileNetV2 + CA** | `MbV2_CA_Reduced` | **83.93%** | 82.35% | **85.25%** | **82.35%** | 970 k |

## Method

- **Data:** [HAM10000](https://doi.org/10.7910/DVN/DBW86T) dermoscopic images as a binary problem: melanoma vs. all other lesion types. The majority class was downsampled to balance the classes (2,226 images), then split randomly into 80% training, 10% validation and 10% test (seed 42). Images were resized to 256 × 256 and augmented with horizontal and vertical flips.
- **Models:** the four configurations in `config.py`. The simplified version keeps one inverted residual block per stage, with expansion factor 4 in most blocks. CA (reduction ratio r = 32) is added inside the inverted residual blocks (`derma/architecture/coordinateAttentionResidual.py`).
- **Transfer learning:** the convolutional layers were pre-trained as the encoder of an autoencoder on CIFAR-100 (`notebooks/TransferLearning/cifar.ipynb`, decoder in `derma/architecture/decoder.py`).
- **Training:** cross-entropy loss, Adam (learning rate 1e-4), batch size 40, 20 epochs.
- **Interpretability:** Grad-CAM saliency maps to compare where each configuration looks (`notebooks/Doc/GradCam.ipynb`).

## Repository structure

```
config.py                     # Paths, random seed and the MobileNetV2 configurations
derma/
  dataset.py                  # Derma dataset class, splits and weighted sampling
  architecture/               # Inverted residual block with Coordinate Attention; autoencoder decoder
  experiment.py, utils.py     # Training and evaluation helpers
  metric.py                   # Classification metrics
notebooks/
  TransferLearning/cifar.ipynb      # 1. Autoencoder pre-training on CIFAR-100
  architecture.ipynb                # 2. Training on the skin lesion datasets
  test_labels.ipynb                 # 3. Evaluation on the test set
  Doc/GradCam.ipynb                 # 4. Grad-CAM saliency maps
  Doc/NetworkConfig.ipynb           # Model summaries (parameters, size)
results/
  metrics_test.csv            # Test metrics reported in the paper
  weights/<model>/            # Pre-trained encoder (features.pth) and trained models (<dataset>/model.pth)
  log/<model>/<dataset>/      # TensorBoard logs
modules/                      # Submodules: AttentionMap and Sparse
```

## Setup

1. Clone the repository with its submodules:
   ```bash
   git clone --recurse-submodules https://github.com/HIRIS-Lab/DermaModelOptimization.git
   ```
   The `AttentionMap` submodule uses an SSH address, so cloning it needs a GitHub SSH key.
2. Install the dependencies: Python 3, PyTorch ≥ 1.9, torchvision 0.12, TensorBoard 2.6, torchinfo 1.6.5, tqdm, pandas, matplotlib and seaborn.

## Data

Download HAM10000 from the [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T); the data is not included in this repository. The `Derma` dataset class expects one folder per class inside `data/` (set in `config.py`):

```
data/
  HAM10000/
    0/    # benign (non-melanoma) images
    1/    # melanoma images
```

## Reproducing the results

1. Run `notebooks/TransferLearning/cifar.ipynb` to pre-train the encoder, or use the weights in `results/weights/<model>/features.pth`.
2. In `notebooks/architecture.ipynb`, set `test` (1: `MbV2`, 2: `MbV2_CA`, 3: `MbV2_CA_Reduced`, 4: `MbV2_Reduced`) and `DB_used = 'HAM10000'`, then run it to train.
3. Run `notebooks/test_labels.ipynb` to evaluate on the test set. Trained models for HAM10000 are in `results/weights/<model>/HAM10000/model.pth`.
4. Run `notebooks/Doc/GradCam.ipynb` for the saliency maps.

The TensorBoard logs in `results/log` also include exploratory runs on a colour-normalised HAM10000 (`HAM_norm`), PH2, ISIC 2019 and ISIC 2020, which are not reported in the paper:

```bash
tensorboard --logdir results/log
```

## Citation

```bibtex
@inproceedings{castro2022towards,
  title     = {Towards Skin Cancer Self-Monitoring through an Optimized MobileNet with Coordinate Attention},
  author    = {Castro-Fernandez, Maria and Hernandez, Abian and Fabelo, Himar and Balea-Fernandez, Francisco J and Ortega, Samuel and Callico, Gustavo M},
  booktitle = {2022 25th Euromicro Conference on Digital System Design (DSD)},
  pages     = {607--614},
  year      = {2022},
  organization = {IEEE Computer Society},
  doi       = {10.1109/DSD57027.2022.00087}
}
```

María Castro-Fernández and Abián Hernández contributed equally to this work.

## Acknowledgements

This work was carried out at the Research Institute for Applied Microelectronics (IUMA), University of Las Palmas de Gran Canaria. It was supported in part by the Spanish Government and the European Union (FEDER funds) through the TALENT-HExPERIA project (HypErsPEctRal Imaging for Artificial intelligence applications), contract PID2020-116417RB-C42.
