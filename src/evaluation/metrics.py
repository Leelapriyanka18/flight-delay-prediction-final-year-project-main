"""
Evaluation Metrics & Visualization Module.
Calculates actual model performance metrics and renders publication-ready plots.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, average_precision_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def calculate_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Computes standard classification metrics from actual predictions.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    auc = None
    pr_auc = None
    if y_prob is not None:
        try:
            auc = float(roc_auc_score(y_true, y_prob))
            pr_auc = float(average_precision_score(y_true, y_prob))
        except Exception:
            auc = 0.5
            
    return {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(auc, 4) if auc is not None else None
        , "PR-AUC": round(pr_auc, 4) if pr_auc is not None else None
    }

def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: str):
    """
    Plots and saves styled confusion matrix.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['On Time (0)', 'Delayed (1)'],
                yticklabels=['On Time (0)', 'Delayed (1)'], ax=ax)
    
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Predicted Label', fontsize=10, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_roc_curves(curves_data: dict, save_path: str):
    """
    Plots ROC curves for baseline and proposed models.
    curves_data format: {model_name: (y_true, y_prob)}
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for idx, (name, (y_true, y_prob)) in enumerate(curves_data.items()):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.3f})', color=colors[idx % len(colors)], linewidth=2)
        
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='Random Chance (AUC = 0.500)')
    ax.set_title('Receiver Operating Characteristic (ROC) Curves', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=10, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=10, fontweight='bold')
    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_precision_recall_curves(curves_data: dict, save_path: str):
    """Plot precision versus recall for selected models on the shared test set."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    for name, (y_true, y_prob) in curves_data.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, linewidth=2, label=f"{name} (AP = {ap:.3f})")
    ax.set_title("Precision-Recall Curves on Held-Out Test Set", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_feature_importance(feature_names, importances, title: str, save_path: str, top_n=15):
    """
    Plots top N feature importances.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    df_imp = df_imp.sort_values(by='Importance', ascending=False).head(top_n)
    
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    palette = ['#ff7f0e' if any(w in feat.lower() for w in ['temp', 'wind', 'vis', 'prec', 'hum', 'press', 'weather']) else '#1f77b4' 
               for feat in df_imp['Feature']]
    
    sns.barplot(data=df_imp, x='Importance', y='Feature', palette=palette, ax=ax)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Relative Importance Weight', fontsize=10, fontweight='bold')
    ax.set_ylabel('Engineered Feature', fontsize=10, fontweight='bold')
    
    # Custom legend note
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#ff7f0e', label='Weather Features'),
        Patch(facecolor='#1f77b4', label='Flight/Schedule Features')
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_baseline_vs_proposed(df_comp: pd.DataFrame, save_path: str):
    """
    Renders bar chart comparing Baseline vs Proposed metrics.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    df_filtered = df_comp[df_comp['Metric'].isin(metrics_to_plot)]
    
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    sns.barplot(data=df_filtered, x='Metric', y='Value', hue='Pipeline', palette='viridis', ax=ax)
    
    ax.set_title('Experimental Evaluation: Existing Baseline vs. Proposed Weather-Integrated System', fontsize=12, fontweight='bold', pad=12)
    ax.set_ylabel('Metric Value (0.0 - 1.0)', fontsize=10, fontweight='bold')
    ax.set_ylim(0.0, 1.05)
    
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(f'{height:.3f}', (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=8, xytext=(0, 3),
                        textcoords='offset points')
            
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
