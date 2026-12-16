import argparse
import gc
import itertools
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import f as f_distribution
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# 1. ARCHITEKTURY: Wspólny enkoder + 3 mechanizmy agregacji czasowej (GAP/GMP/AP)
# ==============================================================================

class TemporalPoolingHead(nn.Module):
    """
    Zunifikowana głowica agregująca reprezentację (B, D, T) wzdłuż osi czasu T:
      - 'gap': Global Average Pooling
      - 'gmp': Global Max Pooling
      - 'attention': Gated / Bahdanau Attention Pooling
    """
    def __init__(self, in_channels: int, pool_type: str = "gap"):
        super().__init__()
        self.pool_type = pool_type.lower()
        if self.pool_type == "attention":
            hidden = max(16, in_channels // 2)
            self.attn = nn.Sequential(
                nn.Conv1d(in_channels, hidden, kernel_size=1),
                nn.Tanh(),
                nn.Conv1d(hidden, 1, kernel_size=1)
            )
        elif self.pool_type not in ("gap", "gmp"):
            raise ValueError(f"Nieznany typ poolingu: {pool_type}")

        self.regressor = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, h: torch.Tensor, return_weights: bool = False):
        # h: (batch, channels, time)
        if self.pool_type == "gap":
            pooled = h.mean(dim=-1)
            weights = None
        elif self.pool_type == "gmp":
            pooled = h.max(dim=-1).values
            weights = None
        elif self.pool_type == "attention":
            scores = self.attn(h).squeeze(1)          # (batch, time)
            weights = torch.softmax(scores, dim=-1)   # (batch, time)
            pooled = torch.sum(h * weights.unsqueeze(1), dim=-1)

        out = self.regressor(pooled).squeeze(-1)
        if return_weights:
            return out, weights
        return out


class CNNTemporalPoolRegressor(nn.Module):
    """Wspólny enkoder 1D-CNN (bez zmiany rozdzielczości czasowej) + wybrany pooling."""
    def __init__(self, in_channels: int, pool_type: str = "gap"):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.head = TemporalPoolingHead(128, pool_type=pool_type)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        h = self.encoder(x)
        return self.head(h, return_weights=return_weights)


class InceptionBlock1D(nn.Module):
    """Wieloskalowy blok Incepcji zachowujący pełną oś czasu T."""
    def __init__(self, in_channels: int, nb_filters: int = 32):
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)
            if in_channels > 1 else nn.Identity()
        )
        b_ch = nb_filters if in_channels > 1 else in_channels
        self.conv_10 = nn.Conv1d(b_ch, nb_filters, kernel_size=9, padding=4, bias=False)
        self.conv_20 = nn.Conv1d(b_ch, nb_filters, kernel_size=19, padding=9, bias=False)
        self.conv_40 = nn.Conv1d(b_ch, nb_filters, kernel_size=39, padding=19, bias=False)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(nb_filters * 4)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        out = torch.cat([
            self.conv_10(z),
            self.conv_20(z),
            self.conv_40(z),
            self.conv_pool(self.maxpool(x))
        ], dim=1)
        return self.act(self.bn(out))


class InceptionTemporalPoolRegressor(nn.Module):
    """Wieloskalowy szkielet InceptionTime + wymienny mechanizm agregacji (GAP/GMP/AP)."""
    def __init__(self, in_channels: int, pool_type: str = "gap", nb_filters: int = 32):
        super().__init__()
        out_ch = nb_filters * 4
        self.block1 = InceptionBlock1D(in_channels, nb_filters=nb_filters)
        self.block2 = InceptionBlock1D(out_ch, nb_filters=nb_filters)
        self.block3 = InceptionBlock1D(out_ch, nb_filters=nb_filters)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch)
        )
        self.act = nn.ReLU()
        self.head = TemporalPoolingHead(out_ch, pool_type=pool_type)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        h = self.block1(x)
        h = self.block2(h)
        h = self.act(self.block3(h) + self.shortcut(x))
        return self.head(h, return_weights=return_weights)


def build_rq3_model(model_name: str, in_channels: int) -> nn.Module:
    if model_name == "cnn_gap":
        return CNNTemporalPoolRegressor(in_channels, pool_type="gap")
    if model_name == "cnn_gmp":
        return CNNTemporalPoolRegressor(in_channels, pool_type="gmp")
    if model_name == "cnn_attn":
        return CNNTemporalPoolRegressor(in_channels, pool_type="attention")
    if model_name == "inception_gap":
        return InceptionTemporalPoolRegressor(in_channels, pool_type="gap")
    if model_name == "inception_gmp":
        return InceptionTemporalPoolRegressor(in_channels, pool_type="gmp")
    if model_name == "inception_attn":
        return InceptionTemporalPoolRegressor(in_channels, pool_type="attention")
    raise ValueError(f"Nieznany model RQ3: {model_name}")


# ==============================================================================
# 2. GENERATORY DANYCH (Syntetyczny benchmark lokalnych impulsów + ładowanie .ts)
# ==============================================================================

def generate_localized_motif_dataset(
    n_samples: int = 300,
    channels: int = 3,
    seq_len: int = 1000,
    motif_len: int = 24,
    noise_std: float = 1.0,
    seed: int = 42
):
    """
    Tworzy kontrolowany zbiór TSER, w którym tło stanowi szum Gaussa N(0, noise_std),
    a wartość docelowa y zależy wyłącznie od krótkiego, lokalnego zdarzenia (motywu)
    o długości motif_len (stanowiącego np. 2.4% długości całego szeregu), umieszczonego
    w losowym miejscu osi czasu.
    """
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, noise_std, size=(n_samples, channels, seq_len)).astype(np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    t_local = np.linspace(0, 2 * np.pi, motif_len, dtype=np.float32)
    base_wave = np.sin(2 * t_local) * np.hanning(motif_len).astype(np.float32)

    for i in range(n_samples):
        # Dwa lokalne zdarzenia (główny impuls w kanale 0 i pomocniczy w kanale 1)
        pos1 = rng.randint(10, seq_len - motif_len - 10)
        amp1 = rng.uniform(1.5, 6.0)
        X[i, 0, pos1:pos1 + motif_len] += amp1 * base_wave

        if channels > 1:
            pos2 = rng.randint(10, seq_len - motif_len - 10)
            amp2 = rng.uniform(0.5, 4.0)
            X[i, 1, pos2:pos2 + motif_len] += amp2 * np.abs(base_wave)
        else:
            amp2 = 0.0

        # Zmienna celu y to nieliniowa kombinacja amplitud lokalnych impulsów
        y[i] = 2.5 * amp1 + 1.5 * (amp2 ** 1.2) + rng.normal(0.0, 0.25)

    return X, y


def load_ts_dataset(path: str):
    """Wczytuje plik .ts przy użyciu loadera projektu lub aeon."""
    try:
        from tser.data import load_ts_file
        res = load_ts_file(path)
        return np.asarray(res[0], dtype=np.float32), np.asarray(res[1], dtype=np.float32)
    except Exception:
        from aeon.datasets import load_from_ts_file
        X, y = load_from_ts_file(path)
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        y = np.asarray(y, dtype=np.float32)
        return X, y


# ==============================================================================
# 3. TRENING, EWALUACJA I ANALIZA ENTROPII UWAGI
# ==============================================================================

def _predict_with_optional_attention(model, data_np, batch_size, device, use_cuda):
    model.eval()
    ds = TensorDataset(torch.tensor(data_np, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds = []
    attn_weights = []

    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                out, w = model(xb, return_weights=True)
            preds.append(np.atleast_1d(out.float().cpu().numpy()))
            if w is not None:
                attn_weights.append(w.float().cpu().numpy())

    pred_arr = np.concatenate(preds, axis=0)
    w_arr = np.concatenate(attn_weights, axis=0) if attn_weights else None
    return pred_arr, w_arr


def compute_attention_localization(weights: np.ndarray) -> dict:
    """
    Mierzy stopień skupienia mechanizmu Attention Pooling na krótkich fragmentach:
      - norm_entropy: znormalizowana entropia Shannona w [0, 1] (0 = pełne skupienie na 1 punkcie, 1 = równomierne uśrednianie jak GAP)
      - max_weight_mean: średnia maksymalna waga uwagi na próbkę
      - top5pct_mass: jaka część całkowitej masy uwagi (1.0) przypada na 5% kroków czasowych
    """
    if weights is None or weights.size == 0:
        return {
            "attn_norm_entropy": np.nan,
            "attn_max_weight": np.nan,
            "attn_top5pct_mass": np.nan
        }
    eps = 1e-12
    T = weights.shape[1]
    ent = -np.sum(weights * np.log(weights + eps), axis=1) / np.log(max(T, 2))
    max_w = np.max(weights, axis=1)

    k = max(1, int(np.ceil(0.05 * T)))
    sorted_w = np.sort(weights, axis=1)[:, ::-1]
    top5_mass = np.sum(sorted_w[:, :k], axis=1)

    return {
        "attn_norm_entropy": float(np.mean(ent)),
        "attn_max_weight": float(np.mean(max_w)),
        "attn_top5pct_mass": float(np.mean(top5_mass))
    }


def train_and_eval_fold(model_name, Xtr, ytr, Xte, yte, epochs=60, batch_size=16, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    n, c, length = Xtr.shape
    scaler = StandardScaler()
    tr = scaler.fit_transform(Xtr.transpose(0, 2, 1).reshape(-1, c)).reshape(n, length, c).transpose(0, 2, 1)
    te = scaler.transform(Xte.transpose(0, 2, 1).reshape(-1, c)).reshape(len(Xte), length, c).transpose(0, 2, 1)

    model = None
    opt = None
    loader = None
    xb = None
    yb = None
    loss = None

    try:
        model = build_rq3_model(model_name, c).to(device)
        loader = DataLoader(
            TensorDataset(torch.tensor(tr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)),
            batch_size=batch_size,
            shuffle=True
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        loss_fn = nn.MSELoss()
        scaler_amp = torch.amp.GradScaler("cuda", enabled=use_cuda)

        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    out = model(xb)
                    loss = loss_fn(out, yb)
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(opt)
                scaler_amp.update()
            scheduler.step()

        pred_te, attn_te = _predict_with_optional_attention(model, te, batch_size, device, use_cuda)
        pred_tr, _ = _predict_with_optional_attention(model, tr, batch_size, device, use_cuda)

        test_rmse = float(np.sqrt(mean_squared_error(yte, pred_te)))
        test_mae = float(mean_absolute_error(yte, pred_te))
        test_r2 = float(r2_score(yte, pred_te))
        train_rmse = float(np.sqrt(mean_squared_error(ytr, pred_tr)))
        loc_metrics = compute_attention_localization(attn_te)

        return {
            "RMSE": test_rmse,
            "MAE": test_mae,
            "R2": test_r2,
            "train_RMSE": train_rmse,
            "gen_gap_RMSE": test_rmse - train_rmse,
            **loc_metrics
        }, attn_te

    finally:
        del model, opt, loader, xb, yb, loss
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()


def calculate_5x2_f_test(cv_df: pd.DataFrame, models: list, metric: str = "RMSE") -> pd.DataFrame:
    rows = []
    for model_a, model_b in itertools.combinations(models, 2):
        diffs = np.zeros((5, 2), dtype=float)
        for rep in range(5):
            for direction in (1, 2):
                va = cv_df.loc[
                    (cv_df["model"] == model_a) & (cv_df["repeat"] == rep) & (cv_df["direction"] == direction),
                    metric
                ].iloc[0]
                vb = cv_df.loc[
                    (cv_df["model"] == model_b) & (cv_df["repeat"] == rep) & (cv_df["direction"] == direction),
                    metric
                ].iloc[0]
                diffs[rep, direction - 1] = float(va) - float(vb)

        num = np.sum(diffs ** 2)
        var_sum = sum(((d1 - (d1 + d2) / 2.0) ** 2 + (d2 - (d1 + d2) / 2.0) ** 2) for d1, d2 in diffs)
        denom = 2.0 * var_sum
        if denom <= 0:
            f_stat, p_val = np.nan, np.nan
        else:
            f_stat = float(num / denom)
            p_val = float(f_distribution.sf(f_stat, 10, 5))

        rows.append({
            "model_A": model_a,
            "model_B": model_b,
            "metric": metric,
            "F_statistic": f_stat,
            "p_value": p_val,
            "significant_0.05": bool(p_val < 0.05) if np.isfinite(p_val) else False
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="RQ3: Eksperyment agregacji czasowej (GAP vs GMP vs Attention)")
    parser.add_argument("--data", type=str, default=None, help="Ścieżka do pliku .ts (np. data/AppliancesEnergy_TRAIN.ts)")
    parser.add_argument("--synthetic", action="store_true", help="Uruchom kontrolowany zbiór syntetyczny lokalnych impulsów")
    parser.add_argument("--config", type=str, default="configs/rq3_temporal_pooling.json", help="Plik konfiguracyjny JSON")
    parser.add_argument("--output", type=str, default="results_rq3", help="Folder wyjściowy")
    args = parser.parse_args()

    cfg = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    epochs = int(cfg.get("epochs", 60))
    batch_size = int(cfg.get("batch_size", 16))
    lr = float(cfg.get("learning_rate", 0.001))
    models = cfg.get("models", ["cnn_gap", "cnn_gmp", "cnn_attn", "inception_gap", "inception_gmp", "inception_attn"])

    if args.synthetic or not args.data:
        syn_cfg = cfg.get("synthetic_params", {})
        X, y = generate_localized_motif_dataset(
            n_samples=int(syn_cfg.get("n_samples", 300)),
            channels=int(syn_cfg.get("channels", 3)),
            seq_len=int(syn_cfg.get("seq_len", 1000)),
            motif_len=int(syn_cfg.get("motif_len", 24)),
            noise_std=float(syn_cfg.get("noise_std", 1.0)),
            seed=seed
        )
        dataset_label = f"synthetic_motif_N{X.shape[0]}_C{X.shape[1]}_L{X.shape[2]}"
    else:
        X, y = load_ts_dataset(args.data)
        dataset_label = os.path.splitext(os.path.basename(args.data))[0]

    os.makedirs(args.output, exist_ok=True)
    print(f"Zbiór danych [{dataset_label}]: X{X.shape}, y{y.shape}")

    # Podziały 5x2 CV
    rng = np.random.RandomState(seed)
    indices = np.arange(len(y))
    splits = []
    for rep in range(5):
        a, b = train_test_split(indices, test_size=0.5, random_state=int(rng.randint(0, 2**31 - 1)), shuffle=True)
        splits.append((rep, 1, a, b))
        splits.append((rep, 2, b, a))

    rows = []
    successful = []
    sample_attention_weights = {}

    for m_name in models:
        print(f"Model RQ3: {m_name}")
        backbone, pool_type = m_name.split("_", 1)
        m_rows = []
        try:
            for rep, direction, tr_idx, te_idx in splits:
                t0 = time.time()
                res, attn_w = train_and_eval_fold(
                    m_name,
                    X[tr_idx], y[tr_idx],
                    X[te_idx], y[te_idx],
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed + rep * 2 + direction
                )
                elapsed = time.time() - t0
                print(
                    f"  [{m_name}] rep={rep} dir={direction} -> "
                    f"RMSE={res['RMSE']:.4f}, MAE={res['MAE']:.4f}, R2={res['R2']:.4f} ({elapsed:.2f} s)"
                )
                m_rows.append({
                    "dataset": dataset_label,
                    "model": m_name,
                    "backbone": backbone,
                    "pooling": pool_type,
                    "repeat": rep,
                    "direction": direction,
                    "fit_time_s": elapsed,
                    **res
                })
                if attn_w is not None and rep == 0 and direction == 1:
                    sample_attention_weights[m_name] = attn_w

            rows.extend(m_rows)
            successful.append(m_name)
        except Exception as e:
            warnings.warn(f"Błąd dla {m_name}: {e}")

    cv_df = pd.DataFrame(rows)
    if cv_df.empty:
        raise RuntimeError("Żaden model RQ3 nie zakończył treningu.")

    cv_df.to_csv(os.path.join(args.output, "rq3_metrics_5x2cv.csv"), index=False)

    summary = (
        cv_df.groupby(["backbone", "pooling", "model"])
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            R2_mean=("R2", "mean"),
            Gen_Gap_RMSE=("gen_gap_RMSE", "mean"),
            Attn_Norm_Entropy=("attn_norm_entropy", "mean"),
            Attn_Top5pct_Mass=("attn_top5pct_mass", "mean"),
            Fit_Time_s=("fit_time_s", "mean")
        )
        .reset_index()
        .sort_values(["backbone", "RMSE_mean"])
    )
    summary.to_csv(os.path.join(args.output, "rq3_summary.csv"), index=False)

    if len(successful) >= 2:
        for metric in ("RMSE", "MAE"):
            f_df = calculate_5x2_f_test(cv_df, successful, metric=metric)
            f_df.to_csv(os.path.join(args.output, f"rq3_5x2cv_F_test_{metric}.csv"), index=False)

    if sample_attention_weights:
        np.savez_compressed(os.path.join(args.output, "rq3_attention_weights_rep0.npz"), **sample_attention_weights)

    print("=== PODSUMOWANIE RQ3 (GAP vs GMP vs Attention Pooling) ===")
    print(summary.to_string(index=False))
    print(f"Wyniki zapisano w: {args.output}")


if __name__ == "__main__":
    main()
