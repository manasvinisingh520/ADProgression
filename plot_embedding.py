"""
Visualize FNN embeddings to gauge class separation.

Loads the exported `z_*` pickles from `FNN_dump.py`, optionally filters by
diagnosis, reduces dimensionality with t-SNE (or PCA), reports silhouette
scores, and plots a 2D scatter colored by AD stage labels.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import pickle
from config import CN
import torch

import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score



use_tSNE = True  # Try PCA instead to see if differences are more apparent

in_file = f"{CN.data_dir}/z_single_head.pickle"
if CN.use_multi_head:
    in_file = f"{CN.data_dir}/z_multi_head.pickle"

# we read data (Z)
with open(in_file, 'rb') as fin:
    z_dev_all, p_dev_all, z_test_all, p_test_all = pickle.load(fin)

#load patient dictionary
with open(f"{CN.data_dir}/train_test_dev_data.pickle", 'rb') as fin:
    patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)

## filter based on class (group), if not none
filter_group = None
plot_p = []
plot_z = []
if filter_group != None:
    for z, p in zip(z_dev_all, p_dev_all):
        pid = p[0]
        iid = p[1]
        group = CN.feature_dict[patient_dict[pid][iid]['group']]
        if group == filter_group:
            plot_p.append(p)
            plot_z.append(z)
else:
    plot_p = p_dev_all
    plot_z = z_dev_all

# Based on pdev, create color labels (0-5)
labels = np.array([CN.feature_dict[patient_dict[pid][iid]['group']] for (pid, iid) in plot_p])

if use_tSNE:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(plot_z)
    tsne = TSNE(n_components=2, perplexity=36, random_state=42)  # Adjust perplexity based on dataset size
    data_2d = tsne.fit_transform(X_scaled)
else:
    # Apply PCA to reduce dimensions from 32 to 2
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(plot_z)

if len(np.unique(labels)) > 1:
    silhouette_2d = silhouette_score(data_2d, labels)
    print(f"Silhouette score ({'t-SNE' if use_tSNE else 'PCA'} 2D projection): {silhouette_2d:.4f}")
    silhouette_original = silhouette_score(plot_z, labels)
    print(f"Silhouette score (original embedding space): {silhouette_original:.4f}")
else:
    print("Silhouette score requires at least 2 distinct groups; skipping calculation.")

# Plot the reduced 2D data
plt.figure(figsize=(8, 6))

#create colors
cmap = plt.get_cmap("RdYlGn_r")
colors = [cmap(i) for i in np.linspace(0,1,6)]

for i, label in enumerate(np.unique(labels)):
    mask = labels == label
    if filter_group:
        color = colors[filter_group]
        label = CN.num2feature[filter_group]
    else:
        color = colors[i]
        label = CN.num2feature[i]
    plt.scatter(data_2d[mask, 0], data_2d[mask, 1],
                color=color, label=label, alpha=0.8, edgecolors='k')

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Projection of 32D Data to 2D")
plt.legend(title='class')
plt.grid(True)
plt.show()
