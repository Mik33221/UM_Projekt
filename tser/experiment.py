import json
import os
import time
import traceback
import warnings
import itertools

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.feature_selection import VarianceThreshold
from scipy.stats import f as f_distribution

from .features import extract_basic, extract_catch22, extract_tsfresh
from .models import build_model
from .deep_models import fit_predict_deep


DEEP = {"cnn", "bigru_attention", "patch_transformer", "inceptiontime", "patchtst"}


def metrics(y, pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred))
    }


def apply_ablation(X, y, cfg):
    """
    Przeprowadza kontrolowaną ablację liczby kanałów (2A) i/lub długości sekwencji (2B).
    Zwraca przekształcone X oraz słownik metadanych ablacji.
    """
    ablation = cfg.get("ablation") or {}
    seed = int(cfg.get("seed", 42))
    rng = np.random.RandomState(seed)

    X_out = np.asarray(X, dtype=np.float32)
    orig_n, orig_c, orig_l = X_out.shape

    info = {
        "orig_channels": int(orig_c),
        "orig_length": int(orig_l),
        "used_channels": int(orig_c),
        "used_length": int(orig_l),
        "channel_mode": "all",
        "seq_mode": "all",
        "selected_channel_indices": list(range(orig_c))
    }

    # 2A: Ablacja liczby kanałów
    max_channels = ablation.get("max_channels")
    channel_ratio = ablation.get("channel_ratio")
    target_c = None
    if max_channels is not None:
        target_c = int(max_channels)
    elif channel_ratio is not None:
        target_c = max(1, int(round(orig_c * float(channel_ratio))))

    if target_c is not None and target_c < orig_c:
        target_c = max(1, target_c)
        ch_mode = ablation.get("channel_mode", "variance")
        if ch_mode == "first":
            idx = np.arange(target_c)
        elif ch_mode == "random":
            idx = np.sort(rng.choice(orig_c, size=target_c, replace=False))
        elif ch_mode == "variance":
            # Wybór kanałów o najwyższej wariancji sygnału (bez użycia y)
            ch_var = np.var(X_out, axis=(0, 2))
            idx = np.sort(np.argsort(ch_var)[::-1][:target_c])
        else:
            raise ValueError(f"Nieznany channel_mode: {ch_mode}")

        X_out = X_out[:, idx, :]
        info["used_channels"] = int(target_c)
        info["channel_mode"] = ch_mode
        info["selected_channel_indices"] = [int(i) for i in idx]

    # 2B: Ablacja długości sekwencji
    seq_len = ablation.get("seq_len")
    seq_ratio = ablation.get("seq_ratio")
    target_l = None
    if seq_len is not None:
        target_l = int(seq_len)
    elif seq_ratio is not None:
        target_l = max(8, int(round(orig_l * float(seq_ratio))))

    if target_l is not None and target_l < orig_l:
        target_l = max(8, target_l)
        s_mode = ablation.get("seq_mode", "truncate_end")
        if s_mode in ("truncate", "truncate_end"):
            X_out = X_out[:, :, -target_l:]
        elif s_mode == "truncate_start":
            X_out = X_out[:, :, :target_l]
        elif s_mode == "downsample":
            time_idx = np.linspace(0, orig_l - 1, target_l, dtype=int)
            X_out = X_out[:, :, time_idx]
        else:
            raise ValueError(f"Nieznany seq_mode: {s_mode}")

        info["used_length"] = int(target_l)
        info["seq_mode"] = s_mode

    return X_out, info


def create_5x2_splits(n, groups=None, seed=42, group_aware=True):
    """
    Tworzy 5 powtórzeń 2-fold CV.
    Każde powtórzenie zawiera dwa odwrotne kierunki trening/test.
    """
    rng = np.random.RandomState(seed)
    indices = np.arange(n)
    splits = []

    for repeat in range(5):
        a, b = train_test_split(
            indices,
            test_size=0.5,
            random_state=int(rng.randint(0, 2**31 - 1)),
            shuffle=True
        )
        splits.append((repeat, 1, a, b))
        splits.append((repeat, 2, b, a))

    return splits


def calculate_5x2_f_test(results, models, metric="RMSE"):
    rows = []

    for model_a, model_b in itertools.combinations(models, 2):
        differences = np.zeros((5, 2), dtype=float)

        for repeat in range(5):
            for direction in (1, 2):
                value_a = results.loc[
                    (results["model"] == model_a) &
                    (results["repeat"] == repeat) &
                    (results["direction"] == direction) &
                    (results["metric"] == metric),
                    "value"
                ]

                value_b = results.loc[
                    (results["model"] == model_b) &
                    (results["repeat"] == repeat) &
                    (results["direction"] == direction) &
                    (results["metric"] == metric),
                    "value"
                ]

                if len(value_a) != 1 or len(value_b) != 1:
                    raise ValueError(
                        f"Niekompletne wyniki dla pary "
                        f"{model_a} vs {model_b}, "
                        f"repeat={repeat}, direction={direction}, "
                        f"metric={metric}. "
                        f"Znaleziono: A={len(value_a)}, B={len(value_b)}"
                    )

                differences[repeat, direction - 1] = (
                    float(value_a.iloc[0]) - float(value_b.iloc[0])
                )

        numerator = np.sum(differences ** 2)
        variances = 0.0

        for i in range(5):
            d1, d2 = differences[i]
            mean_difference = (d1 + d2) / 2.0
            variance_i = (
                (d1 - mean_difference) ** 2 +
                (d2 - mean_difference) ** 2
            )
            variances += variance_i

        denominator = 2.0 * variances

        if denominator <= 0:
            f_stat = np.nan
            p_value = np.nan
        else:
            f_stat = numerator / denominator
            p_value = float(f_distribution.sf(f_stat, 10, 5))

        rows.append({
            "model_A": model_a,
            "model_B": model_b,
            "metric": metric,
            "F_statistic": f_stat,
            "p_value": p_value,
            "significance_0.05": (
                bool(p_value < 0.05)
                if np.isfinite(p_value)
                else False
            )
        })

    return pd.DataFrame(rows)


def _compute_curve_stability(loss_history):
    """Wylicza metryki stabilności procesu uczenia z historii straty epok."""
    arr = np.asarray(loss_history, dtype=float)
    if len(arr) == 0:
        return {}
    tail = arr[-min(10, len(arr)):]
    tail_mean = float(np.mean(tail))
    tail_std = float(np.std(tail))
    tail_cv = float(tail_std / (abs(tail_mean) + 1e-12))

    # Liczba wyraźnych skoków straty (> 2x poprzednia epoka)
    if len(arr) > 1:
        ratios = arr[1:] / (np.maximum(arr[:-1], 1e-12))
        spikes = int(np.sum(ratios > 2.0))
    else:
        spikes = 0

    return {
        "final_train_loss": float(arr[-1]),
        "min_train_loss": float(np.min(arr)),
        "best_epoch": int(np.argmin(arr) + 1),
        "loss_tail10_std": tail_std,
        "loss_tail10_cv": tail_cv,
        "loss_spikes_count": spikes,
        "has_nonfinite_loss": bool(not np.all(np.isfinite(arr)))
    }


def run_experiment(X, y, groups, cfg, output, models_override=None):
    os.makedirs(output, exist_ok=True)

    # Krok 0: Ablacja wymiarów danych (2A: kanały, 2B: długość sekwencji)
    X_proc, ablation_info = apply_ablation(X, y, cfg)
    print(
        f"Dane po ablacji: X{X_proc.shape} "
        f"(kanały: {ablation_info['used_channels']}/{ablation_info['orig_channels']}, "
        f"długość: {ablation_info['used_length']}/{ablation_info['orig_length']})"
    )

    seed = int(cfg.get("seed", 42))
    names = list(models_override or cfg.get(
        "models",
        ["dummy", "cart", "ridge", "svr", "mlp"]
    ))

    splits = create_5x2_splits(
        len(y),
        groups=groups,
        seed=seed,
        group_aware=cfg.get("group_aware", True)
    )

    rows = []
    curve_rows = []
    successful_models = []
    feature_cache = {}

    for name in names:
        print(f"Model: {name}")
        model_results = []
        model_curves = []

        try:
            # Jednorazowa ekstrakcja cech dla całego zbioru (brak wycieku danych)
            feat_key = None
            if name not in DEEP and name not in ("multirocket", "quant"):
                feat_key = (
                    "catch22" if name.startswith("catch22_")
                    else "tsfresh" if name.startswith("tsfresh_")
                    else "basic"
                )
                if feat_key not in feature_cache:
                    t_feat = time.time()
                    print(f"  Ekstrakcja cech [{feat_key}]...")
                    if feat_key == "catch22":
                        feature_cache[feat_key] = extract_catch22(X_proc)
                    elif feat_key == "tsfresh":
                        mode = cfg.get("tsfresh_mode", "efficient")
                        feature_cache[feat_key] = extract_tsfresh(X_proc, mode=mode)
                    else:
                        feature_cache[feat_key] = extract_basic(X_proc)
                    print(f"  Zakończono ekstrakcję [{feat_key}] -> {feature_cache[feat_key].shape} w {time.time() - t_feat:.2f} s")

            for repeat, direction, train_idx, test_idx in splits:
                t0 = time.time()
                Xtr = X_proc[train_idx]
                Xte = X_proc[test_idx]
                ytr = y[train_idx]
                yte = y[test_idx]

                loss_history = []

                if name in DEEP:
                    pred, pred_train, loss_history = fit_predict_deep(
                        name,
                        Xtr,
                        ytr,
                        Xte,
                        epochs=int(cfg.get("epochs", 50)),
                        batch_size=int(cfg.get("batch_size", 16)),
                        lr=float(cfg.get("learning_rate", 0.001)),
                        seed=seed + repeat * 2 + direction,
                        return_details=True
                    )
                elif name == "multirocket":
                    from aeon.transformations.collection.convolution_based import MultiRocket
                    from sklearn.linear_model import RidgeCV

                    transformer = MultiRocket(
                        random_state=seed + repeat * 2 + direction
                    )
                    A = transformer.fit_transform(Xtr)
                    B = transformer.transform(Xte)

                    reg = RidgeCV(alphas=np.logspace(-3, 3, 7))
                    reg.fit(A, ytr)
                    pred = reg.predict(B)
                    pred_train = reg.predict(A)
                elif name == "quant":
                    from aeon.regression.interval_based import QUANTRegressor

                    reg = QUANTRegressor(
                        random_state=seed + repeat * 2 + direction
                    )
                    reg.fit(Xtr, ytr)
                    pred = reg.predict(Xte)
                    pred_train = reg.predict(Xtr)
                else:
                    F_all = feature_cache[feat_key]
                    Ftr, Fte = F_all[train_idx], F_all[test_idx]

                    if cfg.get("feature_selection", True):
                        selector = VarianceThreshold(
                            threshold=float(cfg.get("variance_threshold", 0.0))
                        )
                        Ftr = selector.fit_transform(Ftr)
                        Fte = selector.transform(Fte)

                    model = build_model(
                        name,
                        seed + repeat * 2 + direction
                    )
                    model.fit(Ftr, ytr)
                    pred = model.predict(Fte)
                    pred_train = model.predict(Ftr)

                elapsed = time.time() - t0
                test_res = metrics(yte, pred)
                train_res = metrics(ytr, pred_train)

                # Luka generalizacji (Generalization Gap)
                gen_gap_rmse = test_res["RMSE"] - train_res["RMSE"]
                gen_gap_mae = test_res["MAE"] - train_res["MAE"]
                gen_ratio_rmse = test_res["RMSE"] / (train_res["RMSE"] + 1e-12)

                stability_info = _compute_curve_stability(loss_history)

                print(
                    f"  [{name}] rep={repeat} dir={direction} -> "
                    f"Test RMSE={test_res['RMSE']:.4f}, Train RMSE={train_res['RMSE']:.4f}, "
                    f"Gap={gen_gap_rmse:.4f} ({elapsed:.2f} s)"
                )

                model_results.append({
                    "model": name,
                    "family": "deep" if name in DEEP else "tabular_or_conv",
                    "repeat": repeat,
                    "direction": direction,
                    "used_channels": ablation_info["used_channels"],
                    "used_length": ablation_info["used_length"],
                    "RMSE": test_res["RMSE"],
                    "MAE": test_res["MAE"],
                    "R2": test_res["R2"],
                    "train_RMSE": train_res["RMSE"],
                    "train_MAE": train_res["MAE"],
                    "train_R2": train_res["R2"],
                    "gen_gap_RMSE": gen_gap_rmse,
                    "gen_gap_MAE": gen_gap_mae,
                    "gen_ratio_RMSE": gen_ratio_rmse,
                    "fit_time_s": elapsed,
                    **stability_info
                })

                for ep_idx, ep_loss in enumerate(loss_history, start=1):
                    model_curves.append({
                        "model": name,
                        "repeat": repeat,
                        "direction": direction,
                        "epoch": ep_idx,
                        "train_loss": ep_loss,
                        "used_channels": ablation_info["used_channels"],
                        "used_length": ablation_info["used_length"]
                    })

            rows.extend(model_results)
            curve_rows.extend(model_curves)
            successful_models.append(name)

        except Exception as e:
            print(f"--- BŁĄD DLA MODELU {name} ---")
            traceback.print_exc()
            warnings.warn(f"Model {name} pominięty: {e}")

    cv = pd.DataFrame(rows)

    if cv.empty:
        raise RuntimeError("Żaden model nie zakończył eksperymentu.")

    cv.to_csv(os.path.join(output, "metrics_5x2cv.csv"), index=False)

    if curve_rows:
        pd.DataFrame(curve_rows).to_csv(
            os.path.join(output, "training_curves.csv"), index=False
        )

    # Podsumowanie generalizacji i stabilności między foldami (mean, std, IQR)
    agg_cols = ["RMSE", "MAE", "R2", "train_RMSE", "gen_gap_RMSE", "gen_ratio_RMSE", "fit_time_s"]
    if "loss_tail10_cv" in cv.columns:
        agg_cols.extend(["loss_tail10_cv", "loss_spikes_count"])

    def iqr(s):
        return float(np.nanpercentile(s, 75) - np.nanpercentile(s, 25))

    summary = cv.groupby("model")[agg_cols].agg(["mean", "std", iqr])
    summary.to_csv(os.path.join(output, "metrics_summary.csv"))

    if len(successful_models) >= 2:
        for metric in ["RMSE", "MAE"]:
            f_results = calculate_5x2_f_test(
                cv.melt(
                    id_vars=["model", "repeat", "direction"],
                    value_vars=["RMSE", "MAE", "R2"],
                    var_name="metric",
                    value_name="value"
                ),
                successful_models,
                metric=metric
            )
            f_results.to_csv(
                os.path.join(output, f"5x2cv_F_test_{metric}.csv"),
                index=False
            )

    cfg_out = dict(cfg)
    cfg_out["models"] = successful_models
    cfg_out["ablation_applied"] = ablation_info
    cfg_out["validation"] = "5x2 Cross-Validation"

    with open(os.path.join(output, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2, ensure_ascii=False)

    print("Zapisano wyniki w:", output)
    print("Podsumowanie (RMSE, Generalization Gap, Fold Std):")
    print(summary[["RMSE", "gen_gap_RMSE"]])
