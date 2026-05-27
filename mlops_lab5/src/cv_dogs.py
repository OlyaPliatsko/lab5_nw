import os
import argparse
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from utils import get_device, log_system_resources, save_confusion_matrix, save_training_plot, count_parameters, ensure_dir


class DogsCNN(nn.Module):
    def __init__(self, num_classes, head_type='gap', dropout=0.3, activation='relu'):
        super().__init__()
        self.head_type = head_type
        act = nn.ReLU() if activation == 'relu' else nn.LeakyReLU(0.1)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), act, nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), act, nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), act, nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), act, nn.MaxPool2d(2),
        )
        if head_type == 'gap':
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes)
            )
        else:
            self.pool = nn.Identity()
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(256 * 8 * 8, 256), act,
                nn.Dropout(dropout),
                nn.Linear(256, num_classes)
            )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_loaders(data_dir, img_size, batch_size, num_workers):
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    valid_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_tfms)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=valid_tfms)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, train_ds.classes


def save_class_distribution(data_dir, out_path):
    train_dir = os.path.join(data_dir, 'train')
    classes, counts = [], []
    for c in sorted(os.listdir(train_dir)):
        p = os.path.join(train_dir, c)
        if os.path.isdir(p):
            classes.append(c)
            counts.append(len([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(classes, counts)
    ax.set_title('Dogs: class distribution')
    ax.set_ylabel('Images')
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_image_size_histogram(data_dir, out_path):
    from PIL import Image
    widths, heights = [], []
    for root, _, files in os.walk(os.path.join(data_dir, 'train')):
        for f in files[:5000]:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                try:
                    img = Image.open(os.path.join(root, f))
                    w, h = img.size
                    widths.append(w); heights.append(h)
                except Exception:
                    pass
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(widths, heights, alpha=0.4)
    ax.set_title('Dogs: image sizes')
    ax.set_xlabel('Width')
    ax.set_ylabel('Height')
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def train_one_run(params):
    device = get_device()
    ensure_dir('artifacts/cv')
    train_loader, val_loader, class_names = build_loaders(
        params['data_dir'], params['img_size'], params['batch_size'], params['num_workers']
    )
    model = DogsCNN(len(class_names), params['head_type'], params['dropout'], params['activation']).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
    best_score = -1
    best_path = f"artifacts/cv/best_dogs_{params['run_name']}.pt"
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'grad_norm': []}
    start_time = time.time()

    mlflow.log_params(params)
    mlflow.log_param('num_classes', len(class_names))
    mlflow.log_param('trainable_parameters', count_parameters(model))

    for epoch in range(params['epochs']):
        model.train()
        train_losses, grad_norms = [], []
        for x, y in tqdm(train_loader, desc=f"CV {params['run_name']} epoch {epoch+1}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            grad_norms.append(total_norm)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses, y_true, y_pred = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                preds = logits.argmax(dim=1)
                val_losses.append(loss.item())
                y_true.extend(y.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average='macro')
        grad_norm = float(np.mean(grad_norms))
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['grad_norm'].append(grad_norm)

        mlflow.log_metric('train_loss', train_loss, step=epoch)
        mlflow.log_metric('val_loss', val_loss, step=epoch)
        mlflow.log_metric('val_accuracy', val_acc, step=epoch)
        mlflow.log_metric('val_macro_f1', val_f1, step=epoch)
        mlflow.log_metric('grad_norm', grad_norm, step=epoch)
        log_system_resources(prefix=f'epoch_{epoch+1}')

        score = val_acc - 0.1 * val_loss
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_path)
            mlflow.log_artifact(best_path)

    duration = time.time() - start_time
    mlflow.log_metric('training_duration_sec', duration)
    cm_path = f"artifacts/cv/confusion_matrix_{params['run_name']}.png"
    plot_path = f"artifacts/cv/history_{params['run_name']}.png"
    save_confusion_matrix(y_true, y_pred, class_names, cm_path)
    save_training_plot(history, plot_path, 'Dogs training history')
    mlflow.log_artifacts('artifacts/cv')
    mlflow.pytorch.log_model(model, artifact_path='final_model')
    return max(history['val_acc'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/dogs')
    parser.add_argument('--img_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=2)
    args = parser.parse_args()

    mlflow.set_experiment('Lab5_CV_Dogs_GAP_vs_Flatten')
    ensure_dir('artifacts/cv')
    if os.path.exists(os.path.join(args.data_dir, 'train')):
        save_class_distribution(args.data_dir, 'artifacts/cv/class_distribution.png')
        save_image_size_histogram(args.data_dir, 'artifacts/cv/image_sizes.png')

    runs = [
        {'run_name': '01_baseline_gap', 'head_type': 'gap', 'lr': 1e-3, 'batch_size': 32, 'epochs': 5, 'dropout': 0.2, 'weight_decay': 0.0, 'activation': 'relu'},
        {'run_name': '02_baseline_flatten', 'head_type': 'flatten', 'lr': 1e-3, 'batch_size': 32, 'epochs': 5, 'dropout': 0.2, 'weight_decay': 0.0, 'activation': 'relu'},
        {'run_name': '03_gap_dropout04', 'head_type': 'gap', 'lr': 1e-3, 'batch_size': 32, 'epochs': 6, 'dropout': 0.4, 'weight_decay': 0.0, 'activation': 'relu'},
        {'run_name': '04_flatten_dropout04', 'head_type': 'flatten', 'lr': 1e-3, 'batch_size': 32, 'epochs': 6, 'dropout': 0.4, 'weight_decay': 0.0, 'activation': 'relu'},
        {'run_name': '05_gap_lr0005', 'head_type': 'gap', 'lr': 5e-4, 'batch_size': 32, 'epochs': 7, 'dropout': 0.3, 'weight_decay': 1e-4, 'activation': 'relu'},
    ]
    for p in runs:
        p.update({'data_dir': args.data_dir, 'img_size': args.img_size, 'num_workers': args.num_workers})
        with mlflow.start_run(run_name=p['run_name']):
            train_one_run(p)


if __name__ == '__main__':
    main()
