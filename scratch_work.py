from utils import get_patient_data
from datetime import datetime
import pickle
from config import config as CN
from utils import extract_slice, show_3d, num_of_slices
import numpy as np

"""patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = get_patient_data()

## Find out if any patient has multiple images with different classification
pid_all = (patient_ids_train, patient_ids_dev, patient_ids_test)
total_pids = 0
for i in range(3):
    for pid in pid_all[i]:
        classes = []
        dates = []
        total_pids += 1
        for iid in patient_dict[pid].keys():
            classes.append(patient_dict[pid][iid]['group'])
            dates.append(patient_dict[pid][iid]['date'])
        unique_classes = set(classes)
        sorted_dates = sorted(dates, key=lambda x: datetime.strptime(x, "%m/%d/%Y"))
        print (f"{pid} = {unique_classes}, {sorted_dates}")
        if len(unique_classes) > 1:
            print (f"Found a {pid} in {i} with classes = {unique_classes}")

print (f"Total patients {total_pids}")"""

with open(f"{CN.data_dir}/train_test_dev_data.pickle", 'rb') as fin:
    patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)

#pid = '027_S_4943'
pid = '068_S_4424'
#iid = 'I337442'
iid = 'I498075'
x_min_list, x_max_list = patient_dict[pid][iid]['xs']
fname = patient_dict[pid][iid]['fname']
for i in range(100):
    v = extract_slice(fname, x_min_list, x_max_list, pid, iid)

fname = patient_dict[pid][iid]['fname']
x_min_list, x_max_list = num_of_slices(fname)
print (x_min_list, x_max_list)
#show_3d(fname, plane="axial", pid=pid)
