# Automatic Sleep Stage Classification with a Multi-Channel Hybrid CNN-BiLSTM

End-to-end deep learning pipeline for **subject-independent sleep staging** (Wake, N1, N2, N3, REM) on the
[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) Sleep Cassette recordings, combining a
**bio-heuristic wake-cropping** preprocessing step with a **hybrid CNN-BiLSTM** classifier on three channels
(EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal).

**Author:** Dikra Habsaoui
*Developed as part of the Master MIATE program (Multidisciplinary Faculty of Nador, Université Mohammed Premier, Oujda, Morocco). The accompanying book chapter is co-authored with Imane Chaabani.*

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/dikrahabsaoui/sleep-staging-multichannel-cnn-bilstm)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Preprocessed%20Dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/dikrahabsaoui/sc-preprocessed-230926)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

---

## Highlights

- **Wake-cropping:** raw Sleep Cassette recordings span ~24 h and are dominated by daytime wakefulness.
  The pipeline isolates the main nocturnal sleep period (ignoring naps separated by gaps > 1 h) and keeps
  30-minute wake buffers on each side, without removing a single N1/N2/N3/REM epoch.
- **Multi-channel input:** two EEG derivations + horizontal EOG, converted to STFT log-power spectrograms
  (3 × 40 frequencies × 61 time steps per 30-s epoch). The EOG channel was added specifically to reduce
  REM ↔ N1 confusion.
- **Hybrid CNN-BiLSTM:** a 2D CNN extracts per-epoch spectral features; a 2-layer bidirectional LSTM models
  context across sequences of 5 consecutive epochs (~1.34 M parameters).
- **Strict subject-level split:** 78 subjects / 153 recordings → train 54 subjects (105 recordings),
  validation 12 (24), test 12 (24). No subject appears in more than one partition.
- **Ablation + compression:** compared against standalone CNN and standalone BiLSTM baselines, a model trained
  on uncropped data, and a 30 % L1-magnitude-pruned version of the hybrid.

## Pipeline

```mermaid
flowchart LR
    A["Raw PSG + Hypnogram EDF<br/>(Sleep-EDF Cassette)"] --> B["Wake-cropping<br/>(main sleep period + 30 min buffers)"]
    B --> C["Band-pass 0.25–40 Hz<br/>30-s epochs"]
    C --> D["STFT log-power spectrograms<br/>3 channels"]
    D --> E["Subject-level split<br/>train / val / test"]
    E --> F["CNN feature extractor<br/>(per epoch)"]
    F --> G["2-layer BiLSTM<br/>(sequence of 5 epochs)"]
    G --> H["Classifier<br/>W / N1 / N2 / N3 / REM"]
```

## Results (held-out test set, 12 unseen subjects)

| Model | Training data | Accuracy | Macro F1 | Cohen's κ |
|---|---|---|---|---|
| Standalone CNN | Cropped | 0.7880 | 0.7571 | 0.7150 |
| Standalone BiLSTM | Cropped | 0.7804 | 0.7492 | 0.7056 |
| Hybrid CNN-BiLSTM (dense) | Cropped | 0.7806 | 0.7584 | 0.7084 |
| **Hybrid CNN-BiLSTM, 30 % pruned** | Cropped | **0.7878** | **0.7646** | **0.7167** |
| Hybrid CNN-BiLSTM | Uncropped | 0.9138* | 0.7927* | 0.8275* |

\* Evaluated on the uncropped test set (same 12 subjects), where ~69 % of epochs are easy-to-classify
daytime Wake. This inflates accuracy and κ and is not directly comparable to the cropped rows. The
per-class F1 scores for the sleep stages (N1–REM) are much closer between the two settings.

**Per-class F1, dense hybrid (cropped test set):**

| Wake | N1 | N2 | N3 | REM |
|---|---|---|---|---|
| 0.895 | 0.498 | 0.811 | 0.793 | 0.795 |

Key observations:
- Pruning 30 % of the convolutional and linear weights does **not** degrade performance (it slightly improves it),
  which suggests there is a lot of redundancy and room for lightweight deployment.
- **N1 is still the hardest stage** (F1 ≈ 0.50), which matches what other sleep-staging studies report.
  It is mostly confused with Wake, N2 and REM.
- On cropped data, all three architectures land within ~1 point of each other, so most of the gain comes from
  preprocessing and multi-channel input rather than the specific architecture.

### Figures

| | |
|---|---|
| ![Preprocessing impact](figures/preprocessing_impact.png) | ![Ablation study](figures/ablation_study.png) |
| **Wake-cropping impact** on class distribution and recording length | **Ablation and pruning** comparison on the test set |
| ![Confusion matrix](figures/confusion_matrix.png) | ![ROC curves](figures/multiclass_roc.png) |
| **Normalized confusion matrix** (dense hybrid, cropped) | **One-vs-rest ROC curves** |
| ![Hypnogram](figures/hypnogram_timeline.png) | ![Training curves](figures/training_curves.png) |
| **Predicted vs. true hypnogram** for a test subject | **Training / validation curves** |

Figures for the uncropped model are in [`figures/`](figures/).

## Repository structure

```
.
├── sleep_staging_cnn_bilstm.ipynb   # Full pipeline with outputs (preprocessing, training, evaluation)
├── figures/                         # Result figures exported from the notebook
├── requirements.txt
├── LICENSE
└── README.md
```

## Reproducing

The notebook was developed and run on **Kaggle** (GPU T4). It is split into two phases to fit within the GPU quota:

1. **Phase D (CPU):** download Sleep-EDF and preprocess it into per-subject `.npz` spectrogram files.
2. **Phase B (GPU):** train and evaluate all models.

The easiest way to reproduce it is to open the [Kaggle notebook](https://www.kaggle.com/code/dikrahabsaoui/sleep-staging-multichannel-cnn-bilstm)
and attach the [preprocessed dataset](https://www.kaggle.com/datasets/dikrahabsaoui/sc-preprocessed-230926).
This skips Phase D automatically. To run it locally, install the dependencies and adjust the `/kaggle/...` paths in Section 2:

```bash
pip install -r requirements.txt
```

## Data

This project uses the **Sleep-EDF Database Expanded** (Sleep Cassette subset) from PhysioNet. The data is not
redistributed in this repository.

> Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). Analysis of a sleep-dependent
> neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering*, 47(9), 1185–1194.
>
> Goldberger, A., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for
> complex physiologic signals. *Circulation*, 101(23), e215–e220.

## Citation

An accompanying book chapter is in preparation. Citation details will be added here once it is published.

## License

The code is released under the [MIT License](LICENSE).
