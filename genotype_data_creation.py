"""
This script processes and visualizes genotype data from parents (maternal and paternal).
It reads genetic information from a CSV file, processes it into a dictionary format,
and creates histograms to visualize the distribution of genetic variants.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import sys
import re
import matplotlib.pyplot as plt
import pandas as pd
from config import CN

def dump_genotype(info_file, out_file):
    """
    Process genotype data from a CSV file and save it as a pickle file.
    
    Args:
        info_file (str): Path to input CSV file containing PTID and GENOTYPE columns
        out_file (str): Path where the processed data will be saved as pickle file
    
    The function expects genotype data in format "X/Y" where X is father's gene and Y is mother's gene
    """
    data = pd.read_csv(info_file)
    pid_list = data['PTID']
    genotypes = data['GENOTYPE']
    genotype_dict = {}
    for i, pid in enumerate(pid_list):
        genotype_dict[pid] = [int(i) for i in genotypes[i].split("/")]
    with open(out_file, 'wb') as fout:
        pickle.dump(genotype_dict, fout)


if __name__ == "__main__":
    info_file = f"{CN.data_dir}/genotype.csv"
    out_file = f"{CN.data_dir}/genotype_data.pickle"
    #dump_genotype(info_file, out_file)
    with open(out_file, 'rb') as fin:
        genotype_dict = pickle.load(fin)
    # Find out histogram of two genotypes
    dad_genes = []
    mom_genes = []
    for k, v in genotype_dict.items():
        d, m = v
        dad_genes.append(d)
        mom_genes.append(m)

    # Create visualization with two subplots
    fig, axes = plt.subplots(1,2)
    axes[0].hist(dad_genes, bins = 4, color='blue')
    axes[0].set_title(f"dad genes histogram")
    axes[0].set_xlabel('Gene type')
    axes[0].set_ylabel("Frequency")

    axes[1].hist(mom_genes, bins=4, color='pink')
    axes[1].set_title(f"mom genes histogram")
    axes[1].set_xlabel('Gene type')
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()