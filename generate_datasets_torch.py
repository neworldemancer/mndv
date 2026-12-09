"""PyTorch model training and inference for dataset generation.

This script is called separately from generate_datasets.py to run in an
environment with PyTorch installed: envs/torch (uv project, own .venv).

Usage:
    uv run --project envs/torch python generate_datasets_torch.py <input_pickle> <output_pickle>

Input pickle contains:
    - X: Training data (n_samples, n_features)
    - y: Training labels (n_samples,)
    - X_all: Data to project (n_all, n_features)
    - model_cfg: Model configuration dict
    - dataset_name: Name of dataset (for weight file naming)
    - models_dir: Directory for saving/loading weights
    - image_size: Image dimension (for CNN)

Output pickle contains:
    - embeddings: Projected embeddings (n_all, n_components)
    - train_time: Training time in seconds (0 if loaded from cache)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import pickle
import sys
import time

import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# =============================================================================
# Utility Functions
# =============================================================================

def log(msg):
    """Print with timestamp."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"{timestamp} | {msg}")


def format_time(seconds):
    """Format seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


# =============================================================================
# Model Definitions
# =============================================================================

class FCNModel(nn.Module):
    """Fully Connected Network for classification with embedding extraction."""

    def __init__(self, input_dim, hidden_layers, n_classes, activation='gelu'):
        super().__init__()

        # Build layers
        layers = []
        prev_dim = input_dim

        # Hidden layers (last one is the embedding layer)
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == 'gelu':
                layers.append(nn.GELU())
            elif activation == 'relu':
                layers.append(nn.ReLU())
            prev_dim = hidden_dim

        self.features = nn.Sequential(*layers)

        # Classification head (embedding_dim -> n_classes)
        self.classifier = nn.Linear(hidden_layers[-1], n_classes)

    def forward(self, x):
        """Forward pass returning logits."""
        emb = self.features(x)
        return self.classifier(emb)

    def embed(self, x):
        """Extract embeddings from the last hidden layer."""
        return self.features(x)


class CNNModel(nn.Module):
    """Convolutional Neural Network for classification with embedding extraction."""

    def __init__(self, image_size, channels, n_classes, activation='gelu'):
        super().__init__()

        # Select activation function
        if activation == 'gelu':
            act_fn = nn.GELU
        elif activation == 'relu':
            act_fn = nn.ReLU
        else:
            act_fn = nn.GELU

        # channels = [32, 64, 128, 10] for default config
        # Build conv layers with maxpool
        conv_layers = []
        in_ch = 1

        for i, out_ch in enumerate(channels[:-1]):
            conv_layers.extend([
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                act_fn(),
                nn.MaxPool2d(2)
            ])
            in_ch = out_ch

        # Final 1x1 conv to embedding channels
        conv_layers.extend([
            nn.Conv2d(in_ch, channels[-1], 1),
        ])

        self.features = nn.Sequential(*conv_layers)

        # Global average pooling gives us (batch, channels[-1])
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Classification head
        self.classifier = nn.Linear(channels[-1], n_classes)

    def forward(self, x):
        """Forward pass returning logits."""
        # x: (batch, 784) -> reshape to (batch, 1, 28, 28)
        x = x.view(-1, 1, 28, 28)
        feat = self.features(x)
        emb = self.gap(feat).view(x.size(0), -1)
        return self.classifier(emb)

    def embed(self, x):
        """Extract embeddings after global average pooling."""
        x = x.view(-1, 1, 28, 28)
        feat = self.features(x)
        return self.gap(feat).view(x.size(0), -1)


# =============================================================================
# Training and Inference
# =============================================================================

def train_model(model, X, y, epochs, batch_size, lr, device):
    """Train model and return training time."""
    log(f"Training on {device}...")
    t0 = time.time()

    # Prepare data
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Train
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        epoch_t0 = time.time()
        total_loss = 0
        correct = 0
        total = 0

        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()

        acc = 100. * correct / total
        epoch_time = time.time() - epoch_t0
        log(f"  Epoch {epoch+1}/{epochs}: loss={total_loss/len(loader):.4f}, acc={acc:.1f}% ({format_time(epoch_time)})")

    train_time = time.time() - t0
    log(f"  Training complete ({format_time(train_time)})")
    return train_time


def extract_embeddings(model, X_all, device, batch_size=512):
    """Extract embeddings from trained model."""
    model.eval()

    embeddings_list = []
    n_samples = len(X_all)

    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            batch = X_all[i:i+batch_size]
            batch_tensor = torch.tensor(batch, dtype=torch.float32).to(device)
            emb = model.embed(batch_tensor)
            embeddings_list.append(emb.cpu().numpy())

    return np.vstack(embeddings_list).astype(np.float64)


def process_fcn(data, device):
    """Process FCN model."""
    model_cfg = data['model_cfg']

    name = model_cfg.get('name', 'default')
    hidden = model_cfg['hidden']
    n_components = model_cfg['n_components']
    activation = model_cfg.get('activation', 'gelu')
    epochs = model_cfg.get('epochs', 10)
    batch_size = model_cfg.get('batch_size', 128)
    lr = model_cfg.get('lr', 0.001)

    models_dir = data['models_dir']
    dataset_name = data['dataset_name']
    weights_path = os.path.join(models_dir, f'fcn_{name}_{dataset_name}.pt')

    X = data['X']
    y = data['y']
    X_all = data['X_all']

    input_dim = X.shape[1]
    n_classes = len(np.unique(y))

    model = FCNModel(input_dim, hidden, n_classes, activation)
    model.to(device)

    train_time = 0.0

    # Check for saved weights
    if os.path.exists(weights_path):
        log(f"Loading FCN weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, weights_only=True, map_location=device))
    else:
        log(f"Training FCN '{name}' ({input_dim}D -> {n_components}D)...")
        train_time = train_model(model, X, y, epochs, batch_size, lr, device)

        # Save weights
        os.makedirs(models_dir, exist_ok=True)
        torch.save(model.state_dict(), weights_path)
        log(f"  Saved weights to {weights_path}")

    # Extract embeddings
    log("Extracting embeddings...")
    embeddings = extract_embeddings(model, X_all, device)

    return embeddings, train_time


def process_cnn(data, device):
    """Process CNN model."""
    model_cfg = data['model_cfg']

    name = model_cfg.get('name', 'default')
    channels = model_cfg.get('channels', [32, 64, 128, 10])
    n_components = model_cfg['n_components']
    activation = model_cfg.get('activation', 'gelu')
    epochs = model_cfg.get('epochs', 10)
    batch_size = model_cfg.get('batch_size', 128)
    lr = model_cfg.get('lr', 0.001)

    models_dir = data['models_dir']
    dataset_name = data['dataset_name']
    image_size = data.get('image_size', 28)
    weights_path = os.path.join(models_dir, f'cnn_{name}_{dataset_name}.pt')

    X = data['X']
    y = data['y']
    X_all = data['X_all']

    n_classes = len(np.unique(y))

    model = CNNModel(image_size, channels, n_classes, activation)
    model.to(device)

    train_time = 0.0

    # Check for saved weights
    if os.path.exists(weights_path):
        log(f"Loading CNN weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, weights_only=True, map_location=device))
    else:
        log(f"Training CNN '{name}' (image -> {n_components}D)...")
        train_time = train_model(model, X, y, epochs, batch_size, lr, device)

        # Save weights
        os.makedirs(models_dir, exist_ok=True)
        torch.save(model.state_dict(), weights_path)
        log(f"  Saved weights to {weights_path}")

    # Extract embeddings
    log("Extracting embeddings...")
    embeddings = extract_embeddings(model, X_all, device)

    return embeddings, train_time


def main():
    if len(sys.argv) != 3:
        print("Usage: python generate_datasets_torch.py <input_pickle> <output_pickle>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    log(f"Loading input from {input_path}")
    with open(input_path, 'rb') as f:
        data = pickle.load(f)

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')  # Apple Silicon
    else:
        device = torch.device('cpu')
    log(f"Using device: {device}")

    model_type = data['model_cfg']['type']

    if model_type == 'fcn':
        embeddings, train_time = process_fcn(data, device)
    elif model_type == 'cnn':
        embeddings, train_time = process_cnn(data, device)
    else:
        log(f"Unknown model type: {model_type}")
        sys.exit(1)

    # Save output
    output_data = {
        'embeddings': embeddings,
        'train_time': train_time,
    }

    log(f"Saving output to {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(output_data, f)

    log("Done!")


if __name__ == '__main__':
    main()
