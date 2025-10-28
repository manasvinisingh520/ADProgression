import pydicom
import matplotlib.pyplot as plt
import os
import re
import nibabel as nib

"""# Path to your DICOM file
data_dir = "E:/ADNI1/ADNI/002_S_0413"
file_re = re.compile(".*dcm$")
dir_re = re.compile(".*MP-RAGE.*")
# Read the DICOM file
for dirpath, dirnames, filenames in os.walk(data_dir):
    if not dir_re.match(dirpath):
        pass
    for fname in filenames:
        if file_re.search(fname):
            dicom_data = pydicom.dcmread(os.path.join(dirpath, fname))

            # Extract image data from the DICOM file
            image_data = dicom_data.pixel_array
            print (image_data.shape)

            # Display DICOM metadata (optional)
            #print("DICOM Metadata:")
            #print(dicom_data)

            # Display the image
            plt.figure(figsize=(10, 10))
            plt.imshow(image_data)
            plt.title(f"DICOM Image {fname}")
            plt.axis("off")
            plt.show()"""

#Read NII file
file_path = "F:/ADNI_T1_1.01/ADNI/002_S_0413/MT1__N3m/2015-06-09_07_01_52.0/I649029/ADNI_002_S_0413_MR_MT1__N3m_Br_20160309103222038_S322083_I649029.nii"
img = nib.load(file_path)
data = img.get_fdata()
print(f"Image shape: {data.shape}")