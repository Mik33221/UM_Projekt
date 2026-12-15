import numpy as np
import torch
from aeon.regression.deep_learning import InceptionTimeRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from tsai.models.PatchTST import PatchTST


class CNNRegressor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(96, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class BiGRUAttention(nn.Module):
    def __init__(self, channels, hidden=64):
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden*2, 1)
        self.head = nn.Sequential(nn.Linear(hidden*2, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        h, _ = self.gru(x.transpose(1, 2))
        a = torch.softmax(self.attn(h).squeeze(-1), dim=1)
        pooled = torch.sum(h*a.unsqueeze(-1), dim=1)
        return self.head(pooled).squeeze(-1)

class PatchTransformer(nn.Module):
    """Lekki patch-based Transformer; patch length i stride są parametrami architektury."""
    def __init__(self, channels, length, patch=16, dim=96, heads=4):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(channels*patch, dim)
        n = length // patch
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads,
                 dim_feedforward=dim*2, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
    def forward(self, x):
        # x: batch, channels, time; odcinamy niepełny końcowy patch
        usable = (x.shape[-1] // self.patch)*self.patch
        x = x[:, :, :usable].unfold(-1, self.patch, self.patch)
        x = x.permute(0, 2, 1, 3).flatten(2)
        z = self.encoder(self.proj(x) + self.pos[:, :x.shape[1]])
        return self.head(z.mean(dim=1)).squeeze(-1)


def fit_predict_deep(name, X_train, y_train, X_eval, epochs=30, batch_size=64,
                     lr=1e-3, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n, c, length = X_train.shape
    scaler = StandardScaler()
    tr = X_train.transpose(0, 2, 1).reshape(-1, c)
    ev = X_eval.transpose(0, 2, 1).reshape(-1, c)
    tr = scaler.fit_transform(tr).reshape(n, length, c).transpose(0, 2, 1)
    ev = scaler.transform(ev).reshape(len(X_eval), length, c).transpose(0, 2, 1)

    # InceptionTimeRegressor z aeon ma własną metodę fit/predict
    if name == "inceptiontime":
        model = InceptionTimeRegressor(
            n_epochs=epochs,
            batch_size=batch_size,
            random_state=seed
        )
        model.fit(tr, y_train)
        return model.predict(ev).ravel()

    if name == "cnn":
        model = CNNRegressor(c)
    elif name == "bigru_attention":
        model = BiGRUAttention(c)
    elif name == "patch_transformer":
        model = PatchTransformer(c, length)
    elif name == "patchtst":
        model = PatchTST(c_in=c, seq_len=length, c_out=1)
    else:
        raise ValueError(name)

    model.to(device)
    train_ds = TensorDataset(torch.tensor(tr, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.float32))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb).squeeze(-1)  # .squeeze(-1) naprawia kształt dla PatchTST
            loss = loss_fn(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(ev, dtype=torch.float32).to(device)).squeeze(-1).cpu().numpy()
    return pred
