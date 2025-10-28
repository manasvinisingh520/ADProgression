# Import required libraries
import pydicom  # For handling DICOM medical imaging files
import matplotlib.pyplot as plt  # For plotting/visualization
import os  # For file system operations
import re  # For regular expression operations
from utils import myprint  # Custom utility function for printing
from pathlib import Path  # For handling file paths in a cross-platform way
import pickle  # For serializing/deserializing Python objects
from dataclasses import dataclass

"""
This script processes medical imaging data to create a dictionary mapping patient IDs to their NIfTI (.nii) files.
It searches through specified directories, extracts patient information, and organizes the data by patient ID.
The resulting dictionary is saved as a pickle file for later use.
"""

# Configuration constants
PATIENT_DICT_FNAME = 'D:/sf2025/data/patient_dict_adsp.pickle'
DATA_DIRS = ['F:/ADSP-PHC_ADNI T1 1.0.zip', 'D:/sf2025/data', 'F:/']
DEBUG_LEVEL = 5

# Regular expressions for pattern matching
FILES_WE_NEED_RE = re.compile(".*.nii$")  # Matches .nii files
PATIENT_ID_RE = re.compile(".*\/(\d+_S_\d+)\/.*$")  # Extracts patient ID from path
DATE_TAKEN_RE = re.compile(".*\/(\d{4}-\d{2}-\d{2})_.*")  # Extracts date from path
TYPE_MRI_RE = re.compile(".*\/(A\d+Y[0-9.]+T)\d?\/.*$")  # Extracts MRI type from path
DIR_RE = re.compile(".*ADNI.*")  # Matches ADNI directories

@dataclass
class ImageInfo:
    """Data class to store information about a single medical image."""
    dirpath: str
    filename: str
    date_taken: str = None
    mri_type: str = None

class PatientData:
    """Class to store and manage patient medical imaging data."""
    def __init__(self):
        self.images = []
        self.mri_types = []

    def add_image(self, image_info):
        """Add a new image to the patient's data."""
        self.images.append(image_info)
        if image_info.mri_type and image_info.mri_type not in self.mri_types:
            self.mri_types.append(image_info.mri_type)

    @property
    def image_count(self):
        """Get the total number of images for this patient."""
        return len(self.images)

def process_directory(dirpath):
    """
    Process a directory path to extract relevant information.
    
    Args:
        dirpath: The directory path to process
        
    Returns:
        Tuple containing (patient_id, date_taken, type_mri)
    """
    # Convert Windows-style paths to POSIX format for consistency
    dirpath = Path(dirpath).as_posix()
    
    # Extract information using regex patterns
    patient_id_match = PATIENT_ID_RE.findall(dirpath)
    date_match = DATE_TAKEN_RE.match(dirpath)
    type_mri_match = TYPE_MRI_RE.match(dirpath)
    
    return (
        patient_id_match[0] if patient_id_match else None,
        date_match.group(1) if date_match else None,
        type_mri_match.group(1) if type_mri_match else None
    )

def main():
    """
    Main function to process medical imaging data and create a patient dictionary.
    """
    total_images = 0
    patient_dict = {}

    try:
        # Walk through the directory structure
        for dirpath, dirnames, filenames in os.walk(DATA_DIRS[2]):
            # Skip directories that don't match the ADNI pattern
            if not DIR_RE.match(dirpath):
                myprint(f"{dirpath} is excluded", 3, DEBUG_LEVEL)
                continue

            # Process directory to get patient information
            patient_id, date_taken, type_mri = process_directory(dirpath)
            if not patient_id:
                continue

            # Process each file in the current directory
            for fname in filenames:
                if FILES_WE_NEED_RE.match(fname):
                    myprint(f"Found {fname} in {dirpath}", 3, DEBUG_LEVEL)
                    
                    # Initialize patient data if not exists
                    if patient_id not in patient_dict:
                        patient_dict[patient_id] = PatientData()
                    
                    # Create and add image info
                    image_info = ImageInfo(
                        dirpath=dirpath,
                        filename=fname,
                        date_taken=date_taken,
                        mri_type=type_mri
                    )
                    patient_dict[patient_id].add_image(image_info)

        # Print summary statistics
        for pid, data in patient_dict.items():
            print(f"{pid} = {data.image_count} images, {','.join(data.mri_types) if data.mri_types else 'No MRI types'}")
            total_images += data.image_count

        print(f"Total number of patients = {len(patient_dict)}")
        print(f"Total images = {total_images}")

        # Save the patient dictionary to a pickle file
        with open(PATIENT_DICT_FNAME, "wb") as fout:
            pickle.dump(patient_dict, fout)
        print(f"Successfully saved patient dictionary to {PATIENT_DICT_FNAME}")

    except Exception as e:
        print(f"An error occurred: {str(e)}")
        raise

if __name__ == "__main__":
    main()
