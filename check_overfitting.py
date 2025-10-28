#!/usr/bin/env python3
"""
Script to check for overfitting by analyzing training curves
"""

import matplotlib.pyplot as plt
import numpy as np
import pickle
import os
from resnet18_ad_classifier import ADConfig

def plot_training_curves(history_file):
    """Plot training curves to check for overfitting"""
    
    # Load training history
    with open(history_file, 'rb') as f:
        history = pickle.load(f)
    
    train_losses = history['train_losses']
    val_losses = history['val_losses']
    train_f1_scores = history['train_f1_scores']
    val_f1_scores = history['val_f1_scores']
    
    epochs = range(1, len(train_losses) + 1)
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Loss curves
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: F1 Score curves
    ax2.plot(epochs, train_f1_scores, 'b-', label='Training F1', linewidth=2)
    ax2.plot(epochs, val_f1_scores, 'r-', label='Validation F1', linewidth=2)
    ax2.set_title('Training and Validation F1 Score')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1 Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Loss difference (gap between train and val)
    loss_gap = [t - v for t, v in zip(train_losses, val_losses)]
    ax3.plot(epochs, loss_gap, 'g-', linewidth=2)
    ax3.set_title('Training-Validation Loss Gap')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss Gap')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: F1 Score difference
    f1_gap = [t - v for t, v in zip(train_f1_scores, val_f1_scores)]
    ax4.plot(epochs, f1_gap, 'g-', linewidth=2)
    ax4.set_title('Training-Validation F1 Score Gap')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('F1 Score Gap')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return train_losses, val_losses, train_f1_scores, val_f1_scores

def analyze_overfitting(train_losses, val_losses, train_f1_scores, val_f1_scores):
    """Analyze if the model is overfitting"""
    
    print("=" * 60)
    print("OVERFITTING ANALYSIS")
    print("=" * 60)
    
    # Find best validation metrics
    best_val_loss_epoch = np.argmin(val_losses) + 1
    best_val_f1_epoch = np.argmax(val_f1_scores) + 1
    
    print(f"Best validation loss: {min(val_losses):.4f} at epoch {best_val_loss_epoch}")
    print(f"Best validation F1: {max(val_f1_scores):.4f} at epoch {best_val_f1_epoch}")
    
    # Check for overfitting signs
    print("\n" + "=" * 40)
    print("OVERFITTING INDICATORS")
    print("=" * 40)
    
    # 1. Check if validation loss increases while training loss decreases
    final_train_loss = train_losses[-1]
    final_val_loss = val_losses[-1]
    initial_train_loss = train_losses[0]
    initial_val_loss = val_losses[0]
    
    train_loss_improvement = initial_train_loss - final_train_loss
    val_loss_improvement = initial_val_loss - final_val_loss
    
    print(f"Training loss improvement: {train_loss_improvement:.4f}")
    print(f"Validation loss improvement: {val_loss_improvement:.4f}")
    
    if train_loss_improvement > 0 and val_loss_improvement < 0:
        print("⚠️  OVERFITTING DETECTED: Training loss improved but validation loss got worse!")
    elif train_loss_improvement > val_loss_improvement * 2:
        print("⚠️  POTENTIAL OVERFITTING: Training improved much more than validation")
    else:
        print("✅ No clear overfitting signs in loss curves")
    
    # 2. Check the gap between training and validation metrics
    final_train_f1 = train_f1_scores[-1]
    final_val_f1 = val_f1_scores[-1]
    f1_gap = final_train_f1 - final_val_f1
    
    print(f"\nFinal training F1: {final_train_f1:.4f}")
    print(f"Final validation F1: {final_val_f1:.4f}")
    print(f"F1 Score gap: {f1_gap:.4f}")
    
    if f1_gap > 0.1:
        print("⚠️  LARGE GAP: Training F1 much higher than validation F1")
    elif f1_gap > 0.05:
        print("⚠️  MODERATE GAP: Some overfitting may be occurring")
    else:
        print("✅ Good generalization: Training and validation F1 are close")
    
    # 3. Check if validation metrics are still improving
    last_10_val_losses = val_losses[-10:]
    last_10_val_f1s = val_f1_scores[-10:]
    
    val_loss_trend = "increasing" if last_10_val_losses[-1] > last_10_val_losses[0] else "decreasing"
    val_f1_trend = "decreasing" if last_10_val_f1s[-1] < last_10_val_f1s[0] else "increasing"
    
    print(f"\nLast 10 epochs validation loss trend: {val_loss_trend}")
    print(f"Last 10 epochs validation F1 trend: {val_f1_trend}")
    
    if val_loss_trend == "increasing" and val_f1_trend == "decreasing":
        print("⚠️  CLEAR OVERFITTING: Validation metrics getting worse")
    elif val_loss_trend == "increasing" or val_f1_trend == "decreasing":
        print("⚠️  POTENTIAL OVERFITTING: Some validation metrics declining")
    else:
        print("✅ Good: Validation metrics still improving or stable")
    
    # 4. Recommendations
    print("\n" + "=" * 40)
    print("RECOMMENDATIONS")
    print("=" * 40)
    
    if best_val_loss_epoch < len(val_losses) - 5:
        print(f"💡 Consider using model from epoch {best_val_loss_epoch} (best validation loss)")
    
    if f1_gap > 0.1:
        print("💡 Consider increasing dropout or regularization")
        print("💡 Consider reducing model complexity")
        print("💡 Consider more data augmentation")
    
    if val_loss_trend == "increasing":
        print("💡 Consider reducing learning rate")
        print("💡 Consider early stopping with smaller patience")
    
    print("\n" + "=" * 60)

def main():
    """Main function to analyze overfitting"""
    
    config = ADConfig()
    history_file = f"{config.model_dir}/ad_resnet18_history.pkl"
    
    if not os.path.exists(history_file):
        print(f"❌ History file not found: {history_file}")
        print("Please run the training script first to generate training history.")
        return
    
    print("📊 Analyzing training curves for overfitting...")
    
    # Plot curves and get data
    train_losses, val_losses, train_f1_scores, val_f1_scores = plot_training_curves(history_file)
    
    # Analyze overfitting
    analyze_overfitting(train_losses, val_losses, train_f1_scores, val_f1_scores)

if __name__ == "__main__":
    main() 