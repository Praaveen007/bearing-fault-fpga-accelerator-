# 1D-CNN baseline notebooks (Google Colab)

The CNN baseline that the quantized dense network is compared against. Both notebooks load the
CWRU 12 kHz drive-end recordings from Google Drive, split them **per recording** (never per
window), window them (overlap only for training), train a sequential 1D CNN on 1,024-sample
windows, and evaluate on the non-overlapping test set.

| Notebook | Classes |
|---|---|
| `cnn_baseline_4class.ipynb` | normal, inner race, outer race, ball |
| `cnn_baseline_10class.ipynb` | the same 40 files, labelled by fault type and size (10 classes) |

Each notebook also runs a **shuffled-label sanity check**: the same model is trained on random
labels, and its test accuracy should fall to chance (about 25 % for 4 classes, 10 % for 10). If it
doesn't, information is leaking between the training and test splits.

The 4-class baseline reached 92.55 % with 55,156 parameters (see the main README), compared with
95.57 % on the board for the 3,300-parameter dense network.
