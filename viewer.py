import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import glob
import pickle
from utils import show_3d
from data_generator import MyDataset
from config import config as CN
from torch.utils.data import DataLoader

"""
To view the nii files.
"""
#patient_dict_fname = 'D:/sf2025/data/patient_dict.pickle'
patient_dict_fname = 'D:/sf2025/data/patient_dict_adsp.pickle'

def show_single_image(fname, plot_image_index=None, plane="sagittal"):
    # sagittal -> left to right
    # coronal -> anterior to posterior
    # axial -> inferior to superior
    image = nib.load(fname).get_fdata()
    h, w, num_images = image.shape
    if not plot_image_index:
        plot_image_index = random.randint(0, num_images)
    print (f"plotting index {plot_image_index}")
    plt.imshow(image[:, :, plot_image_index])
    plt.show()

def search_file(directory, filename):
    pattern = os.path.join(directory, '**', filename)
    files = glob.glob(pattern, recursive=True)
    return files

def view_training_samples(sample_count=10):
    """View samples from each class in the training dataset"""
    # Load training data
    with open(f"{CN.data_dir}/train_test_dev_data.pickle", 'rb') as fin:
        patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)
        print(f"Using {len(patient_ids_train)} for training")
    
    # Create dataset and dataloader
    dataset = MyDataset(patient_ids_train, patient_dict, add_mdata=True)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=1, pin_memory=True)

    # Collect samples for each class
    data = {}
    mdata = {}
    for i in range(CN.num_classes):
        data[i] = []
        mdata[i] = []

    counts = [0] * CN.num_classes

    # Collect samples
    for batch_idx, (inputs, labels, xx) in enumerate(dataloader):
        pid = xx[0][0]
        iid = xx[1][0]
        input = inputs.squeeze(0).cpu().numpy()
        label = int(labels[0].cpu().numpy())
        
        if counts[label] < sample_count:
            data[label].append(input)
            mdata[label].append((pid, iid))
            counts[label] += 1

        if sum(counts) >= sample_count * CN.num_classes:
            break

    # Display samples
    for i in range(CN.num_classes):
        for idx in range(sample_count):
            pid, iid = mdata[i][idx]
            title = f"{CN.num2feature[i]}, pid={pid}, iid={iid}"
            show_3d(data[i][idx], plane="axial", pid=title)
            show_3d(data[i][idx], plane="sagittal", pid=title)
            show_3d(data[i][idx], plane="coronal", pid=title)

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    # Choose mode
    print("Choose mode:")
    print("1. View training samples")
    print("2. Browse patient data")
    mode = input("Enter mode (1 or 2): ")

    if mode == "1":
        view_training_samples()
    else:
        ## Load patient_dict
        with open(patient_dict_fname, 'rb') as fin:
            patient_info = pickle.load(fin)

        ## Ask user which patient id to display
        patient_names = [k for k in patient_info.keys()]

        print_more = "yes"

        while print_more == "yes":
            disp_index = -5
            prompt = "more"
            while (prompt == "more"):
                disp_index += 5
                display_info = patient_names[disp_index:disp_index+5]
                prompt = input(f"Please pick the patients to see {display_info}, enter more to see more names, or enter the index\n")

            pid = patient_names[disp_index + int(prompt)]
            pid = "068_S_4424"

            # Ask user which image to display
            sss = ",".join(patient_info[pid]['mri_types'])
            for image in patient_info[pid]['images']:
                print (image)
            print (f"Patient has {len(patient_info[pid]['images'])} images from {sss} MRIs")
            prompt = input("Please specify image index to display\n")
            image_id = int(prompt)
            fname = os.path.join(patient_info[pid]['images'][image_id][0], patient_info[pid]['images'][image_id][1])
            show_3d(fname, plane="coronal", pid=pid)
            show_3d(fname, plane="sagittal", pid=pid)
            show_3d(fname, plane="axial", pid=pid)

            print_more = input("Type yes to add more patients to display\n")

    plt.show()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
