import gc
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from tsai.models.InceptionTime import InceptionTime
from tsai.models.PatchTST import PatchTST


class CNNRegressor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(96, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class BiGRUAttention(nn.Module):
    def __init__(self, channels, hidden=64):
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        h, _ = self.gru(x.transpose(1, 2))
        a = torch.softmax(self.attn(h).squeeze(-1), dim=1)
        pooled = torch.sum(h * a.unsqueeze(-1), dim=1)
        return self.head(pooled).squeeze(-1)


class PatchTransformer(nn.Module):
    """Lekki patch-based Transformer; patch length i stride są parametrami architektury."""
    def __init__(self, channels, length, patch=16, dim=96, heads=4):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(channels * patch, dim)
        n = length // patch
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads,
            dim_feedforward=dim * 2, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x):
        usable = (x.shape[-1] // self.patch) * self.patch
        x = x[:, :, :usable].unfold(-1, self.patch, self.patch)
        x = x.permute(0, 2, 1, 3).flatten(2)
        z = self.encoder(self.proj(x) + self.pos[:, :x.shape[1]])
        return self.head(z.mean(dim=1)).squeeze(-1)


class PatchTSTRegressor(nn.Module):
    """Adapter PatchTST (z tsai) do regresji skalarnej (TSER) ze skalowaniem patch_len."""
    def __init__(self, channels, length):
        super().__init__()
        # Celujemy w ~32-64 patche niezależnie od długości szeregu
        patch_len = max(4, min(128, length // 48))
        stride = max(1, patch_len // 2)
        self.backbone = PatchTST(
            c_in=channels,
            seq_len=length,
            c_out=1,
            patch_len=patch_len,
            stride=stride,
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128
        )
        with torch.no_grad():
            dummy = torch.zeros(1, channels, length)
            out_dim = self.backbone(dummy).numel()
        self.head = nn.Linear(out_dim, 1)

    def forward(self, x):
        z = self.backbone(x).reshape(x.shape[0], -1)
        return self.head(z).squeeze(-1)



def fit_predict_deep(name, X_train, y_train, X_eval, epochs=30, batch_size=32,
                     lr=1e-3, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    n, c, length = X_train.shape
    scaler = StandardScaler()
    tr = X_train.transpose(0, 2, 1).reshape(-1, c)
    ev = X_eval.transpose(0, 2, 1).reshape(-1, c)
    tr = scaler.fit_transform(tr).reshape(n, length, c).transpose(0, 2, 1)
    ev = scaler.transform(ev).reshape(len(X_eval), length, c).transpose(0, 2, 1)

    model = None
    opt = None
    train_ds = None
    loader = None
    eval_ds = None
    eval_loader = None
    xb = None
    yb = None
    loss = None

    try:
        if name == "cnn":
            model = CNNRegressor(c)
        elif name == "bigru_attention":
            model = BiGRUAttention(c)
        elif name == "patch_transformer":
            model = PatchTransformer(c, length)
        elif name == "inceptiontime":
            model = InceptionTime(c_in=c, c_out=1)
        elif name == "patchtst":
            model = PatchTSTRegressor(c, length)
        else:
            raise ValueError(name)

        model.to(device)
        train_ds = TensorDataset(
            torch.tensor(tr, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32)
        )
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        scaler_amp = torch.amp.GradScaler("cuda", enabled=use_cuda)

        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    out = model(xb).squeeze(-1)
                    loss = loss_fn(out, yb)
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(opt)
                scaler_amp.update()

        model.eval()
        eval_ds = TensorDataset(torch.tensor(ev, dtype=torch.float32))
        eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for (xb,) in eval_loader:
                xb = xb.to(device)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    out = model(xb).squeeze(-1)
                preds.append(np.atleast_1d(out.float().cpu().numpy()))

        return np.concatenate(preds, axis=0)

    finally:
        del model, opt, train_ds, loader, eval_ds, eval_loader, xb, yb, loss
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
