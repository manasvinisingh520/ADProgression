#!/usr/bin/env python3
"""
Standalone Model Evaluation for New Models

This script evaluates the three new models (ResNet-18, EfficientNet-B0, Dual-Path CNN)
using a simplified evaluation pipeline that doesn't modify the existing model_evaluator.py.
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import pickle
from collections import Counter

# Import our new models
from resnet18_ad_classifier import ModifiedResNet18
from efficientnet_ad_classifier import EfficientNetAD  
from dual_path_cnn_ad_classifier import DualPathCNN

# Import utilities
from utils import (
    get_patient_data, get_all_slices, generate_f1_score,
    max_repeating_element, min_max_norm
)
from config import CN

class NewModelEvaluator:
    """Standalone evaluator for new models."""
    
    def __init__(self, model_type, model_path):
        """
        Initialize the evaluator.
        
        Args:
            model_type: Type of model ("resnet18", "efficientnet", "dualpath")
            model_path: Path to the model checkpoint
        """
        self.model_type = model_type
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load patient data
        self.patient_ids_train, self.patient_ids_dev, self.patient_ids_test, self.patient_dict = get_patient_data()
        
        # Initialize model
        self._load_model()
        
    def _load_model(self):
        """Load the specified model."""
        try:
            print(f"Loading {self.model_type} model from {self.model_path}")
            
            # Check if model file exists
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file {self.model_path} not found")
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Initialize model based on type
            if self.model_type == "resnet18":
                self.model = ModifiedResNet18()
            elif self.model_type == "efficientnet":
                self.model = EfficientNetAD()
            elif self.model_type == "dualpath":
                self.model = DualPathCNN()
            else:
                raise ValueError(f"Unknown model_type: {self.model_type}")
            
            # Load state dict
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✓ {self.model_type} model loaded successfully")
            
        except Exception as e:
            print(f"✗ Error loading model: {str(e)}")
            raise
    
    def get_count_from_predictions(self, predictions):
        """Count predictions for each class."""
        predictions = np.array(predictions)
        return [np.sum(predictions == i) for i in range(CN.num_classes)]
    
    def process_slices(self, Xs):
        """Process a batch of slices through the model."""
        predictions = []
        n = len(Xs)
        iterations = (n + CN.batch_size - 1) // CN.batch_size
        
        with torch.no_grad():
            for i in range(iterations):
                inputs = Xs[i * CN.batch_size: min(n, (i + 1) * CN.batch_size)]
                inputs = inputs.to(self.device, non_blocking=True)
                
                # Debug: print input shape
                if i == 0:  # Only print for first batch
                    print(f"Input shape before processing: {inputs.shape}")
                
                # Handle input format for different models
                if self.model_type == "resnet18":
                    # ResNet-18 expects single-channel input, but we have 8 channels
                    if inputs.dim() == 4:  # (batch, channels, height, width)
                        if inputs.size(1) == 8:  # 8 channels
                            inputs = inputs[:, 4:5, :, :]  # Use middle slice
                    elif inputs.dim() == 5:  # (batch, slices, channels, height, width)
                        if inputs.size(2) == 8:  # 8 channels
                            inputs = inputs[:, :, 4:5, :, :]  # Use middle slice
                elif self.model_type == "efficientnet":
                    # EfficientNet expects RGB input, convert grayscale to RGB
                    if inputs.dim() == 4:  # (batch, channels, height, width)
                        if inputs.size(1) == 8:  # 8 channels
                            inputs = inputs[:, 4:5, :, :]  # Use middle slice
                        inputs = inputs.repeat(1, 3, 1, 1)  # Convert to RGB
                    elif inputs.dim() == 5:  # (batch, slices, channels, height, width)
                        if inputs.size(2) == 8:  # 8 channels
                            inputs = inputs[:, :, 4:5, :, :]  # Use middle slice
                        inputs = inputs.repeat(1, 1, 3, 1, 1)  # Convert to RGB
                elif self.model_type == "dualpath":
                    # Dual-Path CNN expects single-channel input
                    if inputs.dim() == 4:  # (batch, channels, height, width)
                        if inputs.size(1) == 8:  # 8 channels
                            inputs = inputs[:, 4:5, :, :]  # Use middle slice
                    elif inputs.dim() == 5:  # (batch, slices, channels, height, width)
                        if inputs.size(2) == 8:  # 8 channels
                            inputs = inputs[:, :, 4:5, :, :]  # Use middle slice
                
                outputs = self.model(inputs)
                predictions.extend(torch.argmax(outputs, dim=1, keepdim=False).tolist())
        
        return predictions
    
    def evaluate_model(self, test_patients=None):
        """
        Evaluate the model on test data.
        
        Args:
            test_patients: Optional list of test patient IDs
            
        Returns:
            Dictionary with evaluation results
        """
        if test_patients is None:
            test_patients = self.patient_ids_test
        
        # For quick testing, use only first 10 patients
        test_patients = test_patients[:10]
        
        print(f"Evaluating {self.model_type} model on {len(test_patients)} test patients (quick test mode)")
        
        # Initialize storage
        all_predictions = []
        all_labels = []
        all_predictions_binary = []
        all_labels_binary = []
        
        # Process each patient
        total_patients = len(test_patients)
        for idx, pid in enumerate(test_patients):
            print(f"Processing patient {idx+1}/{total_patients}: {pid}")
            
            for iid in self.patient_dict[pid].keys():
                try:
                    fname = self.patient_dict[pid][iid]['fname']
                    x_min, x_max = self.patient_dict[pid][iid]['xs']
                    condition = self.patient_dict[pid][iid]['group']
                    
                    # Get and process slices
                    Xs = get_all_slices(fname, x_min, x_max, stride=1)
                    predictions = self.process_slices(Xs)
                    
                    # Aggregate predictions (use most frequent)
                    predicted_condition = max_repeating_element(predictions)
                    
                    # Store results
                    all_predictions.append(predicted_condition)
                    all_labels.append(CN.feature_dict[condition])
                    
                    # Binary classification (CN vs others)
                    if condition == "CN":
                        all_labels_binary.append(0)
                    else:
                        all_labels_binary.append(1)
                    
                    # Binary prediction (any non-CN prediction)
                    if predicted_condition > 0:
                        all_predictions_binary.append(1)
                    else:
                        all_predictions_binary.append(0)
                        
                except Exception as e:
                    print(f"Error processing patient {pid}, image {iid}: {str(e)}")
                    continue
        
        # Convert to tensors
        all_predictions = torch.tensor(all_predictions)
        all_labels = torch.tensor(all_labels)
        all_predictions_binary = torch.tensor(all_predictions_binary)
        all_labels_binary = torch.tensor(all_labels_binary)
        
        # Calculate metrics
        accuracy = torch.sum(all_predictions == all_labels).float() / len(all_labels)
        accuracy_binary = torch.sum(all_predictions_binary == all_labels_binary).float() / len(all_labels_binary)
        
        f1, true_pos, true_neg, false_pos, false_neg = generate_f1_score(
            all_predictions, all_labels, 6
        )
        f1_binary, true_pos_b, true_neg_b, false_pos_b, false_neg_b = generate_f1_score(
            all_predictions_binary, all_labels_binary, 2
        )
        
        # Create results dictionary
        results = {
            'model_type': self.model_type,
            'model_path': self.model_path,
            'accuracy': accuracy.item(),
            'accuracy_binary': accuracy_binary.item(),
            'f1_score': f1.item(),
            'f1_score_binary': f1_binary.item(),
            'total_samples': len(all_labels),
            'correct_predictions': torch.sum(all_predictions == all_labels).item(),
            'true_positives': true_pos.item(),
            'false_positives': false_pos.item(),
            'false_negatives': false_neg.item(),
            'confusion_matrix': confusion_matrix(all_labels, all_predictions).tolist(),
            'confusion_matrix_binary': confusion_matrix(all_labels_binary, all_predictions_binary).tolist()
        }
        
        # Print results
        print(f"\n=== {self.model_type.upper()} EVALUATION RESULTS ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Binary Accuracy: {accuracy_binary:.4f}")
        print(f"Binary F1 Score: {f1_binary:.4f}")
        print(f"Total Samples: {len(all_labels)}")
        print(f"Correct Predictions: {torch.sum(all_predictions == all_labels)}")
        print("=" * 40)
        
        return results

def evaluate_all_new_models():
    """
    Evaluate all three new models and return comparison results.
    
    Returns:
        Dictionary containing results for all models
    """
    # Define model configurations
    models = [
        {
            'type': 'resnet18',
            'path': 'I:/sf2025/models/ad_resnet18_best.pth',
            'name': 'ResNet-18'
        },
        {
            'type': 'efficientnet', 
            'path': 'I:/sf2025/models/efficientnet_ad_best.pth',
            'name': 'EfficientNet-B0'
        },
        {
            'type': 'dualpath',
            'path': 'I:/sf2025/models/dualpath_cnn_ad_best.pth', 
            'name': 'Dual-Path CNN'
        }
    ]
    
    results = {}
    
    print("=" * 60)
    print("EVALUATING NEW MODELS")
    print("=" * 60)
    
    for model_config in models:
        model_type = model_config['type']
        model_path = model_config['path']
        model_name = model_config['name']
        
        print(f"\nEvaluating {model_name}...")
        
        # Check if model file exists
        if not os.path.exists(model_path):
            print(f"Warning: Model file {model_path} not found. Skipping {model_name}.")
            continue
            
        try:
            # Create evaluator and evaluate
            evaluator = NewModelEvaluator(model_type, model_path)
            result = evaluator.evaluate_model()
            results[model_name] = result
            
            print(f"✓ {model_name} evaluation completed successfully")
            
        except Exception as e:
            print(f"✗ Error evaluating {model_name}: {str(e)}")
            continue
    
    return results

def create_comparison_table(results):
    """
    Create a comparison table from the results.
    
    Args:
        results: Dictionary of model results
        
    Returns:
        pandas DataFrame with comparison
    """
    if not results:
        print("No results to compare!")
        return None
    
    # Prepare data for DataFrame
    data = []
    for model_name, result in results.items():
        data.append({
            'Model': model_name,
            'Accuracy': f"{result['accuracy']:.4f}",
            'F1 Score': f"{result['f1_score']:.4f}",
            'Binary Accuracy': f"{result['accuracy_binary']:.4f}",
            'Binary F1 Score': f"{result['f1_score_binary']:.4f}",
            'Total Samples': result['total_samples'],
            'Correct Predictions': result['correct_predictions'],
            'True Positives': result['true_positives'],
            'False Positives': result['false_positives'],
            'False Negatives': result['false_negatives']
        })
    
    df = pd.DataFrame(data)
    return df

def plot_comparison(results):
    """
    Create comparison plots for the models.
    
    Args:
        results: Dictionary of model results
    """
    if not results:
        print("No results to plot!")
        return
    
    # Prepare data for plotting
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    f1_scores = [results[name]['f1_score'] for name in model_names]
    binary_accuracies = [results[name]['accuracy_binary'] for name in model_names]
    binary_f1_scores = [results[name]['f1_score_binary'] for name in model_names]
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Multi-class Accuracy comparison
    bars1 = ax1.bar(model_names, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax1.set_title('Multi-class Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars1, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Multi-class F1 Score comparison
    bars2 = ax2.bar(model_names, f1_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax2.set_title('Multi-class F1 Score Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylabel('F1 Score', fontsize=12)
    ax2.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, f1 in zip(bars2, f1_scores):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{f1:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Binary Accuracy comparison
    bars3 = ax3.bar(model_names, binary_accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax3.set_title('Binary Accuracy Comparison', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Accuracy', fontsize=12)
    ax3.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars3, binary_accuracies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Binary F1 Score comparison
    bars4 = ax4.bar(model_names, binary_f1_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax4.set_title('Binary F1 Score Comparison', fontsize=14, fontweight='bold')
    ax4.set_ylabel('F1 Score', fontsize=12)
    ax4.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, f1 in zip(bars4, binary_f1_scores):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{f1:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_comparison_standalone.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Comparison plot saved as 'model_comparison_standalone.png'")

def print_detailed_results(results):
    """
    Print detailed results for each model.
    
    Args:
        results: Dictionary of model results
    """
    print("\n" + "=" * 80)
    print("DETAILED EVALUATION RESULTS")
    print("=" * 80)
    
    for model_name, result in results.items():
        print(f"\n{model_name.upper()}")
        print("-" * 40)
        print(f"Model Path: {result['model_path']}")
        print(f"Multi-class Accuracy: {result['accuracy']:.4f}")
        print(f"Multi-class F1 Score: {result['f1_score']:.4f}")
        print(f"Binary Accuracy: {result['accuracy_binary']:.4f}")
        print(f"Binary F1 Score: {result['f1_score_binary']:.4f}")
        print(f"Total Samples: {result['total_samples']}")
        print(f"Correct Predictions: {result['correct_predictions']}")
        print(f"True Positives: {result['true_positives']}")
        print(f"False Positives: {result['false_positives']}")
        print(f"False Negatives: {result['false_negatives']}")
        
        # Print confusion matrices
        print("\nMulti-class Confusion Matrix:")
        cm = np.array(result['confusion_matrix'])
        print(cm)
        
        print("\nBinary Confusion Matrix:")
        cm_binary = np.array(result['confusion_matrix_binary'])
        print(cm_binary)
        
        # Calculate per-class metrics
        print("\nPer-class metrics:")
        for i in range(6):
            if i < len(cm):
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                print(f"Class {i}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")

def main():
    """Main execution function."""
    print("Starting evaluation of new models...")
    
    # Evaluate all models
    results = evaluate_all_new_models()
    
    if not results:
        print("No models were successfully evaluated!")
        return
    
    # Create comparison table
    comparison_df = create_comparison_table(results)
    if comparison_df is not None:
        print("\n" + "=" * 60)
        print("MODEL COMPARISON TABLE")
        print("=" * 60)
        print(comparison_df.to_string(index=False))
        
        # Save to CSV
        comparison_df.to_csv('model_comparison_results_standalone.csv', index=False)
        print(f"\nComparison table saved as 'model_comparison_results_standalone.csv'")
    
    # Create plots
    plot_comparison(results)
    
    # Print detailed results
    print_detailed_results(results)
    
    # Find best model
    if results:
        best_model = max(results.keys(), key=lambda x: results[x]['f1_score'])
        best_f1 = results[best_model]['f1_score']
        best_acc = results[best_model]['accuracy']
        
        print(f"\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Best Model (by F1 Score): {best_model}")
        print(f"Best F1 Score: {best_f1:.4f}")
        print(f"Best Accuracy: {best_acc:.4f}")
        print("=" * 60)

if __name__ == "__main__":
    main() 