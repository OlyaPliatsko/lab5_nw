import os
import re
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from utils import get_device, log_system_resources, save_confusion_matrix, save_training_plot, save_roc_curve_binary, count_parameters, ensure_dir


def clean_text(text, keep_punctuation=False):
    text = str(text).lower()
    if keep_punctuation:
        text = re.sub(r'[^a-z0-9!?.,;:()\[\]{}+\-*/=<>#_\s]', ' ', text)
    else:
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


class SimpleTokenizer:
    def __init__(self, max_features=12000, keep_punctuation=False):
        self.max_features = max_features
        self.keep_punctuation = keep_punctuation
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}

    def fit(self, texts):
        counter = Counter()
        for text in texts:
            counter.update(clean_text(text, self.keep_punctuation).split())
        for word, _ in counter.most_common(self.max_features - 2):
            self.word2idx[word] = len(self.word2idx)

    def encode(self, text, max_len):
        tokens = clean_text(text, self.keep_punctuation).split()
        ids = [self.word2idx.get(t, 1) for t in tokens[:max_len]]
        if len(ids) < max_len:
            ids += [0] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)


class FakeNewsDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        full_text = str(row['title']) + ' ' + str(row['text'])
        ids = self.tokenizer.encode(full_text, self.max_len)
        title_len = len(str(row['title']).split())
        title_len_norm = min(title_len / 40.0, 1.0)
        label = int(row['label'])
        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'title_len': torch.tensor([title_len_norm], dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.float32)
        }


class FakeNewsModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, ids, title_len):
        emb = self.embedding(ids)
        _, h = self.gru(emb)
        h = torch.cat([h[-2], h[-1]], dim=1)
        combined = torch.cat([h, title_len], dim=1)
        combined = self.dropout(combined)
        return self.classifier(combined).squeeze(1)


def load_data(data_dir):
    train_path = os.path.join(data_dir, 'train.csv')
    if not os.path.exists(train_path):
        raise FileNotFoundError('Потрібен файл data/fake_news/train.csv з колонками: title, text, label')
    df = pd.read_csv(train_path)
    needed = {'title', 'text', 'label'}
    if not needed.issubset(set(df.columns)):
        raise ValueError('CSV має містити колонки: title, text, label')
    df = df.dropna(subset=['title', 'text', 'label'])
    df['label'] = df['label'].astype(int)
    return df


def save_nlp_visualizations(df):
    ensure_dir('artifacts/nlp')
    df['text_len'] = (df['title'].astype(str) + ' ' + df['text'].astype(str)).apply(lambda x: len(x.split()))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df['text_len'], bins=40)
    ax.set_title('Fake News: text length distribution')
    ax.set_xlabel('Words')
    ax.set_ylabel('Count')
    fig.savefig('artifacts/nlp/text_lengths.png', dpi=160)
    plt.close(fig)

    counts = df['label'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(i) for i in counts.index], counts.values)
    ax.set_title('Fake News: class distribution')
    ax.set_xlabel('Label')
    ax.set_ylabel('Count')
    fig.savefig('artifacts/nlp/class_distribution.png', dpi=160)
    plt.close(fig)

    words = Counter()
    for txt in (df['title'].astype(str) + ' ' + df['text'].astype(str)).sample(min(2000, len(df)), random_state=42):
        words.update(clean_text(txt).split())
    most = words.most_common(25)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([w for w, _ in most], [c for _, c in most])
    ax.tick_params(axis='x', rotation=60)
    ax.set_title('Top words')
    plt.tight_layout()
    fig.savefig('artifacts/nlp/top_words.png', dpi=160)
    plt.close(fig)


def train_one_run(params, train_df, val_df):
    device = get_device()
    tokenizer = SimpleTokenizer(params['max_features'], params['keep_punctuation'])
    tokenizer.fit((train_df['title'].astype(str) + ' ' + train_df['text'].astype(str)).tolist())
    train_ds = FakeNewsDataset(train_df, tokenizer, params['max_len'])
    val_ds = FakeNewsDataset(val_df, tokenizer, params['max_len'])
    train_loader = DataLoader(train_ds, batch_size=params['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=params['batch_size'], shuffle=False)

    model = FakeNewsModel(len(tokenizer), params['embed_dim'], params['hidden_dim'], params['dropout']).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
    best_f1 = -1
    best_path = f"artifacts/nlp/best_fake_news_{params['run_name']}.pt"
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'grad_norm': []}
    start_time = time.time()

    mlflow.log_params(params)
    mlflow.log_param('vocab_size', len(tokenizer))
    mlflow.log_param('trainable_parameters', count_parameters(model))

    for epoch in range(params['epochs']):
        model.train()
        train_losses, grad_norms = [], []
        for batch in tqdm(train_loader, desc=f"NLP {params['run_name']} epoch {epoch+1}", leave=False):
            ids = batch['ids'].to(device)
            title_len = batch['title_len'].to(device)
            labels = batch['label'].to(device)
            optimizer.zero_grad()
            logits = model(ids, title_len)
            loss = criterion(logits, labels)
            loss.backward()
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            grad_norms.append(total_norm ** 0.5)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses, y_true, y_pred, y_score = [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                ids = batch['ids'].to(device)
                title_len = batch['title_len'].to(device)
                labels = batch['label'].to(device)
                logits = model(ids, title_len)
                loss = criterion(logits, labels)
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).long()
                val_losses.append(loss.item())
                y_true.extend(labels.cpu().numpy().astype(int))
                y_pred.extend(preds.cpu().numpy().astype(int))
                y_score.extend(probs.cpu().numpy())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred)
        grad_norm = float(np.mean(grad_norms))
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['grad_norm'].append(grad_norm)
        mlflow.log_metric('train_loss', train_loss, step=epoch)
        mlflow.log_metric('val_loss', val_loss, step=epoch)
        mlflow.log_metric('val_accuracy', val_acc, step=epoch)
        mlflow.log_metric('val_f1', val_f1, step=epoch)
        mlflow.log_metric('grad_norm', grad_norm, step=epoch)
        log_system_resources(prefix=f'epoch_{epoch+1}')

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({'model_state': model.state_dict(), 'word2idx': tokenizer.word2idx, 'params': params}, best_path)
            mlflow.log_artifact(best_path)

    duration = time.time() - start_time
    mlflow.log_metric('training_duration_sec', duration)
    cm_path = f"artifacts/nlp/confusion_matrix_{params['run_name']}.png"
    plot_path = f"artifacts/nlp/history_{params['run_name']}.png"
    roc_path = f"artifacts/nlp/roc_{params['run_name']}.png"
    save_confusion_matrix(y_true, y_pred, ['real/0', 'fake/1'], cm_path)
    save_training_plot(history, plot_path, 'Fake News training history')
    auc_value = save_roc_curve_binary(y_true, y_score, roc_path)
    mlflow.log_metric('auc_roc', auc_value)

    mistakes = val_df.reset_index(drop=True).copy()
    mistakes = mistakes.iloc[:len(y_true)].copy()
    mistakes['prediction'] = y_pred
    mistakes['prob_fake'] = y_score
    mistakes = mistakes[mistakes['label'].astype(int).values != np.array(y_pred)]
    mistakes.head(20).to_csv(f"artifacts/nlp/mistakes_{params['run_name']}.csv", index=False)

    mlflow.log_artifacts('artifacts/nlp')
    mlflow.pytorch.log_model(model, artifact_path='final_model')
    return best_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/fake_news')
    args = parser.parse_args()
    ensure_dir('artifacts/nlp')
    df = load_data(args.data_dir)
    save_nlp_visualizations(df)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    mlflow.set_experiment('Lab5_NLP_Fake_News_Text_Length')

    runs = [
        {'run_name': '01_baseline_no_punct', 'keep_punctuation': False, 'lr': 1e-3, 'batch_size': 64, 'epochs': 4, 'dropout': 0.3, 'weight_decay': 0.0, 'embed_dim': 100, 'hidden_dim': 128, 'max_features': 12000, 'max_len': 160},
        {'run_name': '02_with_punct', 'keep_punctuation': True, 'lr': 1e-3, 'batch_size': 64, 'epochs': 4, 'dropout': 0.3, 'weight_decay': 0.0, 'embed_dim': 100, 'hidden_dim': 128, 'max_features': 12000, 'max_len': 160},
        {'run_name': '03_dropout05', 'keep_punctuation': False, 'lr': 1e-3, 'batch_size': 64, 'epochs': 5, 'dropout': 0.5, 'weight_decay': 1e-5, 'embed_dim': 100, 'hidden_dim': 128, 'max_features': 12000, 'max_len': 160},
        {'run_name': '04_hidden256', 'keep_punctuation': False, 'lr': 8e-4, 'batch_size': 64, 'epochs': 5, 'dropout': 0.4, 'weight_decay': 1e-5, 'embed_dim': 128, 'hidden_dim': 256, 'max_features': 15000, 'max_len': 180},
        {'run_name': '05_lr0005', 'keep_punctuation': True, 'lr': 5e-4, 'batch_size': 32, 'epochs': 6, 'dropout': 0.4, 'weight_decay': 1e-4, 'embed_dim': 128, 'hidden_dim': 128, 'max_features': 15000, 'max_len': 180},
    ]
    for p in runs:
        with mlflow.start_run(run_name=p['run_name']):
            train_one_run(p, train_df, val_df)


if __name__ == '__main__':
    main()
