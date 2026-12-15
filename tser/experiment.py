import json
import os
import warnings
import itertools
import time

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

        # Pierwszy kierunek
        splits.append((repeat, 1, a, b))

        # Drugi kierunek - zamiana treningu i testu
        splits.append((repeat, 2, b, a))
        
    return splits


def prepare_features(X_train, X_test, cfg, name="basic"):
    if name.startswith("catch22_"):
        F_train = extract_catch22(X_train)
        F_test = extract_catch22(X_test)
    elif name.startswith("tsfresh_"):
        mode = cfg.get("tsfresh_mode", "efficient")
        F_train = extract_tsfresh(X_train, mode=mode)
        F_test = extract_tsfresh(X_test, mode=mode)
    else:
        F_train = extract_basic(X_train)
        F_test = extract_basic(X_test)

    if cfg.get("feature_selection", True):
        selector = VarianceThreshold(
            threshold=float(cfg.get("variance_threshold", 0.0))
        )
        F_train = selector.fit_transform(F_train)
        F_test = selector.transform(F_test)

    return F_train, F_test



def calculate_5x2_f_test(results, models, metric="RMSE"):

    rows = []

    for model_a, model_b in itertools.combinations(models, 2):

        # Pięć powtórzeń, po dwa kierunki w każdym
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

        # Suma kwadratów różnic z 10 podziałów
        numerator = np.sum(differences ** 2)

        # Wariancja różnic dla każdego z pięciu powtórzeń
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

            p_value = float(
                f_distribution.sf(f_stat, 10, 5)
            )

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



def run_experiment(X, y, groups, cfg, output, models_override=None):

    os.makedirs(output, exist_ok=True)

    seed = int(cfg.get("seed", 42))
    names = models_override or cfg.get(
        "models",
        ["dummy", "cart", "ridge", "svr", "mlp"]
    )

    names = list(names)

    # 5 powtórzeń x 2 kierunki = 10 podziałów
    splits = create_5x2_splits(
        len(y),
        groups=groups,
        seed=seed,
        group_aware=cfg.get("group_aware", True)
    )

    rows = []
    successful_models = []
    
    feature_cache = {}

    for name in names:
        print(f"\nModel: {name}")
        model_results = []
        try:
            if name not in DEEP and name not in ("multirocket", "quant"):
                feat_key = (
                    "catch22" if name.startswith("catch22_")
                    else "tsfresh" if name.startswith("tsfresh_")
                    else "basic"
                )
                if feat_key not in feature_cache:
                    print(f"  Ekstrakcja cech: {feat_key}...")
                    if feat_key == "catch22":
                        feature_cache[feat_key] = extract_catch22(X)
                    elif feat_key == "tsfresh":
                        mode = cfg.get("tsfresh_mode", "efficient")
                        feature_cache[feat_key] = extract_tsfresh(X, mode=mode)
                    else:
                        feature_cache[feat_key] = extract_basic(X)

            for repeat, direction, train_idx, test_idx in splits:
                Xtr = X[train_idx]
                Xte = X[test_idx]

                ytr = y[train_idx]
                yte = y[test_idx]

                t0 = time.time()

                if name in DEEP:

                    pred = fit_predict_deep(
                        name,
                        Xtr,
                        ytr,
                        Xte,
                        epochs=int(cfg.get("epochs", 20)),
                        batch_size=int(cfg.get("batch_size", 64)),
                        lr=float(cfg.get("learning_rate", 0.001)),
                        seed=seed + repeat * 2 + direction
                    )

                elif name == "multirocket":

                    from aeon.transformations.collection.convolution_based import (
                        MultiRocket
                    )
                    from sklearn.linear_model import RidgeCV

                    transformer = MultiRocket(
                        random_state=seed + repeat * 2 + direction
                    )

                    A = transformer.fit_transform(Xtr)
                    B = transformer.transform(Xte)

                    reg = RidgeCV(
                        alphas=np.logspace(-3, 3, 7)
                    )

                    reg.fit(A, ytr)
                    pred = reg.predict(B)
                elif name == "quant":

                    from aeon.regression.interval_based import QUANTRegressor

                    reg = QUANTRegressor(
                        random_state=seed + repeat * 2 + direction
                    )
                    reg.fit(Xtr, ytr)
                    pred = reg.predict(Xte)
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

                result = metrics(yte, pred)

                model_results.append({
                    "model": name,
                    "repeat": repeat,
                    "direction": direction,
                    **result
                })
                print(f"  [{name}] repeat={repeat} dir={direction} -> {time.time() - t0:.2f} s")

            rows.extend(model_results)
            successful_models.append(name)


        except Exception as e:

            import traceback

            print(f"\n--- BŁĄD DLA MODELU {name} ---")

            traceback.print_exc()

    # Wyniki wszystkich 10 podziałów
    cv = pd.DataFrame(rows)

    if cv.empty:
        raise RuntimeError("Żaden model nie zakończył eksperymentu.")

    cv.to_csv(
        os.path.join(output, "metrics_5x2cv.csv"),
        index=False
    )

    # Średnie i odchylenia standardowe - statystyki opisowe
    summary = (
        cv.groupby("model")[["RMSE", "MAE", "R2"]]
        .agg(["mean", "std"])
    )

    summary.to_csv(
        os.path.join(output, "metrics_summary.csv")
    )

    if len(successful_models) < 2:
        raise RuntimeError(
            "F-test wymaga co najmniej dwóch poprawnie "
            "wytrenowanych modeli."
        )

    # F-test dla wszystkich par modeli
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
    cfg_out["validation"] = "5x2 Cross-Validation"
    cfg_out["f_test"] = "Dietterich 5x2 CV F-test"

    with open(
        os.path.join(output, "run_config.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(cfg_out, f, indent=2, ensure_ascii=False)

    print("\nZapisano wyniki w:", output)
    print("\nPodsumowanie:")
    print(summary)

    print("\nEksperyment zakończony.")
