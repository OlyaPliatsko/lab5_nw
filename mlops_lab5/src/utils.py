import os
import time
import psutil
import torch
import mlflow
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score, accuracy_score, roc_curve, auc


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def log_system_resources(prefix='system'):
    mlflow.log_metric(f'{prefix}_cpu_percent', psutil.cpu_percent(interval=None))
    mlflow.log_metric(f'{prefix}_ram_percent', psutil.virtual_memory().percent)
    if torch.cuda.is_available():
        mlflow.log_metric(f'{prefix}_gpu_memory_allocated_mb', torch.cuda.memory_allocated() / 1024**2)
        mlflow.log_metric(f'{prefix}_gpu_memory_reserved_mb', torch.cuda.memory_reserved() / 1024**2)


def save_confusion_matrix(y_true, y_pred, class_names, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    plt.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_training_plot(history, path, title='Training history'):
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, values in history.items():
        ax.plot(values, label=key)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_roc_curve_binary(y_true, y_score, path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    ax.plot([0, 1], [0, 1], linestyle='--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return roc_auc


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def timer():
    return time.time()
