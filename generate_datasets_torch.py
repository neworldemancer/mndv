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
    - embeddings: Projected embeddings (n_all, n_components); for cvae (n_p_true, n_all, n_components)
    - train_time: Training time in seconds (0 if loaded from cache)
    - extras (cvae only): per-point pred / z_std / pix_std / cls_std / p_pred / p_label, each
      (n_p_true, n_all), + p_true
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import pickle
import sys
import time

import numpy as np
import torch
from torch import nn, optim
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


# =============================================================================
# CVAE: image + (label, p_true) -> latent -> clean image (+ per-pixel std),
# correct class (+ per-class score std)
# =============================================================================

class CVAEModel(nn.Module):
    """Conditional VAE over an image and a label of known trustworthiness.

    Encoder: a small CNN turns the image into a grid of tokens; a class token is built from
    [one-hot label, p_true]; a transformer encoder (self-attention) mixes the class token with the
    image tokens, and the class token's output gives the latent mean and log-variance.
    Decoder (from z): image mean + log-std per pixel, class score mean + log-std per class.
    """

    def __init__(self, image_size, n_classes, n_latent, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        if image_size % 4:
            raise ValueError(f"cvae needs image_size divisible by 4, got {image_size}")
        self.image_size, self.n_classes = image_size, n_classes
        self.g = image_size // 4                                    # token grid side (28 -> 7)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.GELU(),    # 28 -> 14
            nn.Conv2d(32, d_model, 3, stride=2, padding=1), nn.GELU(),  # 14 -> 7
        )
        self.pos = nn.Parameter(torch.zeros(1, self.g * self.g, d_model))
        self.cls_in = nn.Linear(n_classes + 1, d_model)             # [one-hot label, p_true]
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.to_latent = nn.Linear(d_model, 2 * n_latent)           # -> mu, logvar
        self.dec_fc = nn.Sequential(nn.Linear(n_latent, 64 * self.g * self.g), nn.GELU())
        self.dec_img = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),  # 7 -> 14
            nn.ConvTranspose2d(32, 2, 4, stride=2, padding=1),              # 14 -> 28: mean, log-std
        )
        self.dec_cls = nn.Sequential(nn.Linear(n_latent, 128), nn.GELU(),
                                     nn.Linear(128, 2 * n_classes))         # score mean, log-std

    def encode(self, x, label_onehot, p_true):
        s = self.image_size
        tok = self.cnn(x.view(-1, 1, s, s)).flatten(2).transpose(1, 2) + self.pos  # (B, g*g, d)
        cls = self.cls_in(torch.cat([label_onehot, p_true[:, None]], dim=1))[:, None]
        h = self.mixer(torch.cat([cls, tok], dim=1))[:, 0]
        mu, logvar = self.to_latent(h).chunk(2, dim=1)
        return mu, logvar.clamp(-10, 6)

    def decode(self, z):
        s, g = self.image_size, self.g
        img = self.dec_img(self.dec_fc(z).view(-1, 64, g, g))
        img_mean = torch.sigmoid(img[:, 0]).reshape(-1, s * s)
        img_logstd = img[:, 1].reshape(-1, s * s).clamp(-5, 2)
        cls_mean, cls_logstd = self.dec_cls(z).chunk(2, dim=1)
        return img_mean, img_logstd, cls_mean, cls_logstd.clamp(-5, 3)


def cvae_augment(x, y, n_classes, image_size, gen):
    """Training-time corruption: returns (x_aug, label_onehot, p_true). Targets stay the clean x, y.

    Image: random rotation (+-12 deg) and shift (+-2 px), Gaussian noise (std ~ U(0, 0.2)), and with
    prob 0.5 one erased rectangle (up to 10x10 px).
    Label: p_true is 0 (25%), 1 (25%) or ~ U(0, 1) (50%), so the export conditions 0 / 1 are seen often;
    with prob 1 - p_true the label is replaced by a uniformly random class.
    So p_true = 0 carries no label information, p_true = 1 is the true label.
    """
    import torch.nn.functional as F
    B, s, dev = x.shape[0], image_size, x.device
    img = x.view(B, 1, s, s)
    ang = (torch.rand(B, device=dev, generator=gen) - 0.5) * (2 * np.pi * 12 / 180)
    shift = (torch.rand(B, 2, device=dev, generator=gen) - 0.5) * (2 * 2 * 2 / s)  # +-2 px in [-1, 1] units
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1),
                         torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    img = F.grid_sample(img, F.affine_grid(theta, img.shape, align_corners=False), align_corners=False)
    img = img + torch.randn(img.shape, device=dev, generator=gen) * torch.rand(B, 1, 1, 1, device=dev, generator=gen) * 0.2
    # random erasing: one rectangle per image, applied to half of the batch
    hw = torch.randint(3, 11, (B, 2), device=dev, generator=gen)
    y0 = (torch.rand(B, device=dev, generator=gen) * (s - hw[:, 0])).long()
    x0 = (torch.rand(B, device=dev, generator=gen) * (s - hw[:, 1])).long()
    r = torch.arange(s, device=dev)
    rows = (r[None] >= y0[:, None]) & (r[None] < (y0 + hw[:, 0])[:, None])
    cols = (r[None] >= x0[:, None]) & (r[None] < (x0 + hw[:, 1])[:, None])
    erase = rows[:, :, None] & cols[:, None, :] & (torch.rand(B, 1, 1, device=dev, generator=gen) < 0.5)
    img = img.masked_fill(erase[:, None], 0.0).clamp(0, 1)

    u = torch.rand(B, device=dev, generator=gen)
    p_true = torch.where(u < 0.25, 0.0, torch.where(u < 0.5, 1.0, torch.rand(B, device=dev, generator=gen)))
    swap = torch.rand(B, device=dev, generator=gen) > p_true
    label = torch.where(swap, torch.randint(0, n_classes, (B,), device=dev, generator=gen), y)
    return img.reshape(B, -1), F.one_hot(label, n_classes).float(), p_true


def cvae_loss(model, x_aug, onehot, p_true, x_clean, y, beta, cls_weight, n_mc=8):
    """Heteroscedastic image NLL + cls_weight * MC heteroscedastic classification NLL + beta * KL.

    The image NLL is summed over all pixels, so without cls_weight it outweighs the class term ~1000x.
    """
    import torch.nn.functional as F
    mu, logvar = model.encode(x_aug, onehot, p_true)
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    img_mean, img_logstd, cls_mean, cls_logstd = model.decode(z)
    nll_img = (0.5 * ((x_clean - img_mean) / torch.exp(img_logstd)) ** 2 + img_logstd).sum(1).mean()
    # sample class scores from N(mean, std), average the softmax over samples (Kendall & Gal 2017)
    eps = torch.randn((n_mc,) + cls_mean.shape, device=cls_mean.device)
    logp = F.log_softmax(cls_mean[None] + eps * torch.exp(cls_logstd)[None], dim=-1)  # (T, B, C)
    logp_y = logp.gather(-1, y[None, :, None].expand(n_mc, -1, 1)).squeeze(-1)
    nll_cls = -(torch.logsumexp(logp_y, 0) - np.log(n_mc)).mean()
    kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean()
    correct = cls_mean.argmax(1).eq(y).float().mean()
    return nll_img + cls_weight * nll_cls + beta * kl, (nll_img.item(), nll_cls.item(), kl.item(), correct.item())


# p_true values the embeddings are exported at, with the true label; they become layer_idx 0, 1, 2
CVAE_P_TRUE = (0.0, 0.5, 1.0)


def process_cvae(data, device):
    """Train (or load) the CVAE, then embed X_all with the true label at each p_true in CVAE_P_TRUE.

    Returns embeddings (n_p, n_all, n_latent) and extras: per condition and point the predicted class,
    latent std (rms over dims), mean per-pixel std, the predicted class's score std, and the mean output
    probability (softmax averaged over sampled scores) of the predicted class and of the true class, all
    computed at z = mu.
    """
    cfg = data['model_cfg']
    name = cfg.get('name', 'default')
    n_latent = cfg['n_components']
    epochs, batch_size, lr = cfg.get('epochs', 20), cfg.get('batch_size', 256), cfg.get('lr', 1e-3)
    beta, cls_weight = cfg.get('beta', 1.0), cfg.get('cls_weight', 100.0)
    image_size = data.get('image_size', 28)
    weights_path = os.path.join(data['models_dir'], f"cvae_{name}_{data['dataset_name']}.pt")

    X, y, X_all = data['X'], data['y'], data['X_all']
    n_classes = len(np.unique(y))
    model = CVAEModel(image_size, n_classes, n_latent, cfg.get('d_model', 64),
                      cfg.get('n_heads', 4), cfg.get('n_layers', 2)).to(device)

    train_time = 0.0
    if os.path.exists(weights_path):
        log(f"Loading CVAE weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, weights_only=True, map_location=device))
    else:
        log(f"Training CVAE '{name}' (image + label/p_true -> {n_latent}D latent), "
            f"beta={beta}, cls_weight={cls_weight}...")
        t0 = time.time()
        Xt = torch.tensor(X, dtype=torch.float32, device=device)
        yt = torch.tensor(y, dtype=torch.long, device=device)
        gen = torch.Generator(device=device).manual_seed(0)
        opt = optim.Adam(model.parameters(), lr=lr)
        model.train()
        for epoch in range(epochs):
            perm = torch.randperm(len(Xt), device=device, generator=gen)
            sums, n = np.zeros(5), 0
            for i in range(0, len(Xt), batch_size):
                b = perm[i:i + batch_size]
                x_aug, onehot, p_true = cvae_augment(Xt[b], yt[b], n_classes, image_size, gen)
                loss, parts = cvae_loss(model, x_aug, onehot, p_true, Xt[b], yt[b], beta, cls_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sums += np.array([loss.item(), *parts])
                n += 1
            m = sums / n
            log(f"  Epoch {epoch+1}/{epochs}: loss={m[0]:.1f} (img {m[1]:.1f}, cls {m[2]:.3f}, "
                f"kl {m[3]:.1f}), acc={100*m[4]:.1f}% on corrupted inputs")
        train_time = time.time() - t0
        log(f"  Training complete ({format_time(train_time)})")
        os.makedirs(data['models_dir'], exist_ok=True)
        torch.save(model.state_dict(), weights_path)
        log(f"  Saved weights to {weights_path}")

    log(f"Extracting embeddings at p_true = {CVAE_P_TRUE} with the true label...")
    model.eval()
    if len(X_all) != 2 * len(y):
        raise ValueError("cvae expects X_all = [X, X_zoomed] (labels are reused for the zoomed half)")
    y_all = np.concatenate([y, y])
    emb = np.zeros((len(CVAE_P_TRUE), len(X_all), n_latent))
    extras = {k: np.zeros((len(CVAE_P_TRUE), len(X_all)))
              for k in ('pred', 'z_std', 'pix_std', 'cls_std', 'p_pred', 'p_label')}
    gen = torch.Generator(device=device).manual_seed(1)
    with torch.no_grad():
        for k, p in enumerate(CVAE_P_TRUE):
            for i in range(0, len(X_all), 2048):
                xb = torch.tensor(X_all[i:i + 2048], dtype=torch.float32, device=device)
                yb = torch.tensor(y_all[i:i + 2048], dtype=torch.long, device=device)
                onehot = torch.nn.functional.one_hot(yb, n_classes).float()
                mu, logvar = model.encode(xb, onehot, torch.full((len(xb),), p, device=device))
                _, img_logstd, cls_mean, cls_logstd = model.decode(mu)
                pred = cls_mean.argmax(1)
                sl = slice(i, i + len(xb))
                emb[k, sl] = mu.cpu().numpy()
                extras['pred'][k, sl] = pred.cpu().numpy()
                extras['z_std'][k, sl] = torch.exp(0.5 * logvar).pow(2).mean(1).sqrt().cpu().numpy()
                extras['pix_std'][k, sl] = torch.exp(img_logstd).mean(1).cpu().numpy()
                extras['cls_std'][k, sl] = torch.exp(cls_logstd).gather(1, pred[:, None])[:, 0].cpu().numpy()
                # mean output probabilities: softmax averaged over 32 samples of the class scores
                eps = torch.randn((32,) + cls_mean.shape, device=device, generator=gen)
                probs = torch.softmax(cls_mean[None] + eps * torch.exp(cls_logstd)[None], -1).mean(0)
                extras['p_pred'][k, sl] = probs.gather(1, pred[:, None])[:, 0].cpu().numpy()
                extras['p_label'][k, sl] = probs.gather(1, yb[:, None])[:, 0].cpu().numpy()
    extras['p_true'] = np.array(CVAE_P_TRUE)
    return emb, train_time, extras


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

    extras = None
    if model_type == 'fcn':
        embeddings, train_time = process_fcn(data, device)
    elif model_type == 'cnn':
        embeddings, train_time = process_cnn(data, device)
    elif model_type == 'cvae':
        embeddings, train_time, extras = process_cvae(data, device)
    else:
        log(f"Unknown model type: {model_type}")
        sys.exit(1)

    # Save output
    output_data = {
        'embeddings': embeddings,
        'train_time': train_time,
    }
    if extras is not None:
        output_data['extras'] = extras

    log(f"Saving output to {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(output_data, f)

    log("Done!")


if __name__ == '__main__':
    main()
