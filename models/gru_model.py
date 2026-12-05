"""
Model 5: PyTorch GRU (Gated Recurrent Unit) meta-learner.

Architecture (simple and beginner-friendly):
- 1 or 2 GRU layers with a small hidden dimension (default 64)
- Fully connected output layer predicting 4 values: [x_center, y_center, width, height]
- Trained with MSE Loss, Adam optimizer, and early stopping on validation loss.
- Supports CPU and optional GPU acceleration.
"""

import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config


class GRUNet(nn.Module):
    """Simple GRU network for sequential bounding box prediction."""

    def __init__(self, input_dim, hidden_dim=config.RNN_HIDDEN_DIM, num_layers=config.RNN_NUM_LAYERS, dropout=0.1):
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.fc = nn.Linear(hidden_dim, 4)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        out, _ = self.gru(x)
        # Use the hidden output at the final time step
        last_step = out[:, -1, :]
        pred_box = self.fc(last_step)
        return pred_box


def get_torch_device():
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_gru(
    X_train_seq,
    y_train,
    X_val_seq,
    y_val,
    hidden_dim=config.RNN_HIDDEN_DIM,
    num_layers=config.RNN_NUM_LAYERS,
    batch_size=config.RNN_BATCH_SIZE,
    epochs=config.RNN_EPOCHS,
    learning_rate=config.RNN_LEARNING_RATE,
    patience=config.RNN_EARLY_STOPPING_PATIENCE,
    seed=config.RANDOM_SEED,
):
    """
    Train the PyTorch GRU meta-learner with early stopping on validation MSE loss.
    Returns (model, history_dict, training_time_sec).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_torch_device()

    input_dim = X_train_seq.shape[2]
    model = GRUNet(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers).to(device)

    train_dataset = TensorDataset(
        torch.tensor(X_train_seq, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val_seq, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    no_improve_count = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                val_losses.append(loss.item())

        avg_train = float(np.mean(train_losses))
        avg_val = float(np.mean(val_losses))
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f"  [GRU] Early stopping triggered at epoch {epoch} (best val MSE: {best_val_loss:.6f})")
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    return model, history, train_time


def predict_gru(model, X_seq):
    """Predict bounding boxes [x_c, y_c, w, h] for a batch of feature sequences."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        tensor_x = torch.tensor(X_seq, dtype=torch.float32).to(device)
        preds = model(tensor_x).cpu().numpy()
    return preds


def save_gru(model, path, metadata):
    """Save GRU model weights and architecture metadata."""
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_gru(path):
    """Load a saved GRU model and move it to the active device."""
    device = get_torch_device()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    meta = checkpoint["metadata"]
    model = GRUNet(
        input_dim=meta["input_dim"],
        hidden_dim=meta["hidden_dim"],
        num_layers=meta["num_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, meta
