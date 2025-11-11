"""
Plot histograms showing how slice-level prediction counts distribute per class.

Loads the multi-head prediction dump (`prediction_over_slices_stride1_mh_no_norm_test.pickle`),
aggregates per-patient slice counts for each ground-truth group, and renders a
grid of histograms to inspect class-specific biases in the raw slice outputs.
"""

import numpy as np

from utils import load_model
from utils import get_patient_data
from config import CN
import pickle
import matplotlib.pyplot as plt
from utils import create_dataloader

# Get patient info
patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = get_patient_data()

# get X, Y, pinfo data
with open(f"{CN.data_dir}/prediction_over_slices_stride1_mh_no_norm_test.pickle", 'rb') as fin:
    #X_train, Y_train, pinfo_train, X_dev, Y_dev, pinfo_dev, X_test, Y_test, pinfo_test = pickle.load(fin)
    X_test, Y_test, pinfo_test = pickle.load(fin)


def get_prediction_counts(X, Y, pinfo, all_fnn_preds, group = 0):
    predictions = []
    for x, y, p in zip(X, Y, pinfo):
        if y == group:
            for i, count in enumerate(x):
                predictions.extend([i] * count)
    return predictions

cmap = plt.get_cmap("RdYlGn_r")
colors = [cmap(i) for i in np.linspace(0, 1, CN.num_classes)]

fig, axes = plt.subplots(2, 3, figsize=(12,8))
data = []

# Get fnn predictions
if 0:
    model = load_model("fnn_final_stride1")
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_v = np.max(X_dev, axis=1, keepdims=True)
    X_dev_normalized = X_dev / max_v
    loader, dataset = create_dataloader(X_dev_normalized, Y_dev, shuffle=False)
    all_fnn_preds = []
    for batch_idx, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs,_ = model(inputs)
        all_fnn_preds.extend(torch.argmax(outputs, dim=1))

for group in range(CN.num_classes):
    data.append(get_prediction_counts(X_test, Y_test, pinfo_test, None, group = group))
for i, ax in enumerate(axes.flat):
    ax.hist(data[i], bins = CN.num_classes, density=True, color=colors[i], edgecolor='black', alpha = 0.7)
    ax.set_title(f"Class {CN.num2feature[i]}")
    ax.set_xlabel("Class")
    ax.set_ylabel("Normalized Prediction")

plt.tight_layout()
plt.show()
