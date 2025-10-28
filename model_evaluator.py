"""
Model Evaluation Pipeline for Medical Scan Classification

This script implements a comprehensive evaluation pipeline for medical scan classification models.
It provides functionality for:
1. Evaluating model performance using various metrics (F1 score, confusion matrix)
2. Processing predictions in different modes (max repeating, max prediction)
3. Handling both binary and multi-class classification scenarios
4. Generating detailed evaluation reports

The evaluation can be performed on individual models or in a comparative manner.
"""

import os
import numpy as np
import torch
import pickle
from sklearn.metrics import confusion_matrix
import nibabel as nib

from utils import (
    extract_slice, min_max_norm, show_3d, get_all_slices, load_model,
    max_repeating_element, generate_f1_score, tick,
    get_patient_data, create_dataloader, extend_X
)
from model_utils import eval_model, eval_fnn_model
from config import CN
CN.use_multi_head = False

class ModelEvaluator:
    """Class to handle model evaluation and prediction processing."""
    
    def __init__(self, use_multi_head=CN.use_multi_head, fnn_extend_inputs=CN.fnn_extend_inputs):
        """
        Initialize the ModelEvaluator.
        
        Args:
            use_multi_head: Whether to use multi-head model architecture
            fnn_extend_inputs: Whether to use extended inputs for FNN
        """
        self.use_multi_head = use_multi_head
        print(f"use_multi_head: {self.use_multi_head}")
        self.fnn_extend_inputs = fnn_extend_inputs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Configuration flags
        self.max_repeating = False  # Use most frequent prediction as final prediction
        self.max_prediction = False  # Use maximum prediction value
        self.dump_count_data = False  # Flag to save prediction counts
        
        # Load patient data
        self.patient_ids_train, self.patient_ids_dev, self.patient_ids_test, self.patient_dict = get_patient_data()
        
        # Initialize models
        self._initialize_models()
        
    def _initialize_models(self):
        """Initialize and load the required models."""
        try:
            if not self.use_multi_head:
                print("loading model resnet_duplicate2")
                self.xy_for_fnn_out_file = f"{CN.data_dir}/prediction_over_slices_stride1.pickle"
                self.model = load_model("resnet_duplicate2")
                self.fnn_model = load_model("fnn_mh")
            else:
                self.xy_for_fnn_out_file = f"{CN.data_dir}/prediction_over_slices_stride1_mh_no_norm_test.pickle"
                # Load the fixed model with dropout layer
                model_path = "resnet101_multi_head_all_features_z_predicts_all"
                self.model = torch.load(f'{CN.model_dir}/{model_path}/{model_path}_fixed.pth', weights_only=False)
                self.fnn_model = load_model("fnn_mh_extended_inputs")
            
            self.model.eval()
            self.fnn_model.eval()
            print("Models initialized successfully")
        except Exception as e:
            print(f"Error initializing models: {str(e)}")
            raise

    @staticmethod
    def get_count_from_predictions(x):
        """
        Count the number of predictions for each class in the input array.
        
        Args:
            x: Array of predictions
            
        Returns:
            List containing count of predictions for each class
        """
        x = np.array(x)
        return [np.sum(x == i) for i in range(CN.num_classes)]

    def get_predictions(self, pids, stride):
        """
        Process medical scans and generate predictions for a set of patient IDs.
        
        Args:
            pids: List of patient IDs to process
            stride: Stride value for processing scan slices
            
        Returns:
            If dump_count_data is True:
                X_all: Array of prediction counts
                Y_all: Array of true labels
                pinfo: Array of patient information
            Otherwise:
                Various prediction and label tensors along with evaluation metrics
        """
        lineno = [0]
        # estimate total work
        all_work = 0
        for pid in pids:
            all_work += len(self.patient_dict[pid].keys())

        # Initialize storage
        all_predictions = []
        all_predictions_binary = []
        all_labels_binary = []
        all_labels = []
        X_all = []
        Y_all = []
        pinfo = []

        # Process each patient's scans
        for pid in pids:
            for iid in self.patient_dict[pid].keys():
                try:
                    pinfo.append((pid, iid))
                    fname = self.patient_dict[pid][iid]['fname']
                    x_min, x_max = self.patient_dict[pid][iid]['xs']
                    
                    # Get and process slices
                    Xs = get_all_slices(fname, x_min, x_max, stride)
                    predictions = self._process_slices(Xs)
                    condition = self.patient_dict[pid][iid]['group']

                    if self.dump_count_data:
                        X_all.append(self.get_count_from_predictions(predictions))
                        Y_all.append(CN.feature_dict[condition])
                    else:
                        print("No error")
                        self._handle_predictions(
                            predictions, condition,
                            all_predictions, all_predictions_binary,
                            all_labels, all_labels_binary,
                            pid, iid
                        )
                except Exception as e:
                    print(f"Error processing patient {pid}, image {iid}: {str(e)}")
                    continue
                tick(lineno, all_work)

        return self._prepare_output(
            X_all, Y_all, pinfo,
            all_predictions, all_predictions_binary,
            all_labels, all_labels_binary
        )

    def _process_slices(self, Xs):
        """Process a batch of slices through the model."""
        predictions = []
        n = len(Xs)
        iterations = (n + CN.batch_size - 1) // CN.batch_size

        with torch.no_grad():
            for i in range(iterations):
                inputs = Xs[i * CN.batch_size: min(n, (i + 1) * CN.batch_size)]
                inputs = inputs.to(self.device, non_blocking=True)
                if self.use_multi_head:
                    z, (outputs, age, sex, dad_gene, mom_gene) = self.model(inputs)
                else:
                    outputs = self.model(inputs)
                predictions.extend(torch.argmax(outputs, dim=1, keepdim=False).tolist())
        return predictions

    def _handle_predictions(
        self,
        predictions,
        condition,
        all_predictions,
        all_predictions_binary,
        all_labels,
        all_labels_binary,
        pid=None,
        iid=None
    ):
        """Handle prediction processing and label assignment."""
        if self.max_repeating:
            predicted_condition = max_repeating_element(predictions)
        elif self.max_prediction:
            predicted_condition = max(predictions)
        else:
            xx = self.get_count_from_predictions(predictions)
            
            # Add extended features only for multi-head mode or when using fnn_mh_extended_inputs
            if self.use_multi_head:
                # Get patient data for extended features
                if pid is not None and iid is not None:
                    age = self.patient_dict[pid][iid]['age'] / 100.0 # normalize age to 0-1
                    sex = 0 if self.patient_dict[pid][iid]['sex'].lower() == "m" else 1
                    
                    # Try to get genotype data
                    try:
                        with open(f"{CN.data_dir}/genotype_data.pickle", 'rb') as fin:
                            genotype_dict = pickle.load(fin)
                        if pid in genotype_dict:
                            dad_gene, mom_gene = genotype_dict[pid]
                        else:
                            dad_gene, mom_gene = 0, 0
                    except (FileNotFoundError, KeyError):
                        dad_gene, mom_gene = 0, 0
                    
                    dad_gene /= 4.0
                    mom_gene /= 4.0
                    
                    # Combine prediction counts with extended features
                    extended_features = [age, sex, dad_gene, mom_gene]
                    xx.extend(extended_features)
                else:
                    # Fallback: use zeros for extended features
                    xx.extend([0, 0, 0, 0])
            
            xx = torch.tensor(xx, dtype=torch.float32).unsqueeze(0)
            input = xx.to(self.device)
            
            with torch.no_grad():
                output, _ = self.fnn_model(input)
            predicted_condition = torch.argmax(output, dim=1).item()

        # Handle binary predictions
        if np.sum(predictions) > 0:
            all_predictions_binary.append(1)
        elif self.max_prediction:
            all_predictions_binary.append(0)

        # Store predictions and labels
        all_predictions.append(predicted_condition)
        all_labels.append(CN.feature_dict[condition])
        if condition == "CN":
            all_labels_binary.append(0)
        else:
            all_labels_binary.append(1)

    def _prepare_output(
        self,
        X_all,
        Y_all,
        pinfo,
        all_predictions,
        all_predictions_binary,
        all_labels,
        all_labels_binary
    ):
        """Prepare the output based on the dump_count_data flag."""
        if self.dump_count_data:
            return np.array(X_all), np.array(Y_all), np.array(pinfo)

        # Convert to tensors and calculate metrics
        all_predictions = torch.tensor(all_predictions)
        all_labels = torch.tensor(all_labels)
        all_predictions_binary = torch.tensor(all_predictions_binary)
        all_labels_binary = torch.tensor(all_labels_binary)

        # Calculate and print metrics
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        print(f"Confusion Matrix:\n{conf_matrix}")
        
        # Calculate accuracy
        accuracy = torch.sum(all_predictions == all_labels).float() / len(all_labels)
        accuracy_binary = torch.sum(all_predictions_binary == all_labels_binary).float() / len(all_labels_binary)
        
        f1, true_pos, true_neg, false_pos, false_neg = generate_f1_score(
            all_predictions, all_labels, 6
        )
        f1_b, true_pos_b, true_neg_b, false_pos_b, false_neg_b = generate_f1_score(
            all_predictions_binary, all_labels_binary, 2
        )
        
        # Debug information
        print(f"Total samples: {len(all_labels)}")
        print(f"Correct predictions: {torch.sum(all_predictions == all_labels)}")
        print(f"True positives: {true_pos}, False positives: {false_pos}, False negatives: {false_neg}")
        print(f"Accuracy: {accuracy:.4f}, Binary Accuracy: {accuracy_binary:.4f}")
        print(f"F1 Score: {f1:.4f}, Binary F1 Score: {f1_b:.4f}")
        
        # Check if they're actually the same
        if abs(accuracy - f1) < 1e-6:
            print("WARNING: Accuracy and F1 score are identical - this suggests an issue with the calculation!")
        
        # Manual F1 calculation for verification
        from sklearn.metrics import f1_score as sklearn_f1
        sklearn_f1_score = sklearn_f1(all_labels.numpy(), all_predictions.numpy(), average='micro')
        print(f"Sklearn F1 Score: {sklearn_f1_score:.4f}")
        print(f"Difference: {abs(f1 - sklearn_f1_score):.6f}")

        return all_predictions, all_labels, all_predictions_binary, all_labels_binary

def main():
    """Main execution function."""
    try:
        # Initialize evaluator
        evaluator = ModelEvaluator()
        evaluator.dump_count_data = False  # Set to True if you want to save count data

        # Process and save test data
        X_test, Y_test, pinfo_test = evaluator.get_predictions(
            evaluator.patient_ids_test, stride=1
        )
        print(f"Saving data to {evaluator.xy_for_fnn_out_file}")
        with open(evaluator.xy_for_fnn_out_file, 'wb') as fout:
            pickle.dump((X_test, Y_test, pinfo_test), fout)

        # Load and process saved data
        with open(evaluator.xy_for_fnn_out_file, 'rb') as fin:
            X_train, Y_train, pinfo_train, X_dev, Y_dev, pinfo_dev, X_test, Y_test, pinfo_test = pickle.load(fin)

        # Prepare data
        if CN.fnn_extend_inputs:
            X, Y, P = extend_X(
                X_train, Y_train, pinfo_train,
                X_dev, Y_dev, pinfo_dev,
                X_test, Y_test, pinfo_test
            )
        else:
            X = (X_train, X_dev, X_test)
            Y = (Y_train, Y_dev, Y_test)
            P = (pinfo_train, pinfo_dev, pinfo_test)

        # Final evaluation
        loader, dataset = create_dataloader(X[2], Y[2], shuffle=False)
        eval_fnn_model(evaluator.fnn_model, dataset, loader, loss_func=None)

        # Collect final predictions
        all_predictions = []
        all_labels = []
        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(loader):
                inputs, labels = inputs.to(evaluator.device, non_blocking=True), labels.to(evaluator.device, non_blocking=True)
                outputs, _ = evaluator.fnn_model(inputs)
                xx = torch.argmax(outputs, dim=1)
                all_predictions.extend([x.item() for x in xx])
                all_labels.extend([x.item() for x in labels])

        # Calculate and display final evaluation metrics
        all_predictions = torch.tensor(all_predictions)
        all_labels = torch.tensor(all_labels)
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        print("Final Confusion Matrix:")
        print(conf_matrix)
        
        # Calculate final accuracy
        final_accuracy = torch.sum(all_predictions == all_labels).float() / len(all_labels)
        f1, true_pos, true_neg, false_pos, false_neg = generate_f1_score(all_predictions, all_labels, 6)
        print(f"Final Accuracy: {final_accuracy:.4f}")
        print(f"Final F1 Score: {f1:.4f}")
        print(f"stride = 1, f1 = {f1:.4f}")

    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        raise

if __name__ == "__main__":
    main()
