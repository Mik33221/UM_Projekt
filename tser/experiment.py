import json, os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from .features import extract_basic
from .models import build_model
from .deep_models import fit_predict_deep
from sklearn.feature_selection import VarianceThreshold

DEEP = {"cnn", "bigru_attention", "patch_transformer"}

def metrics(y, pred):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MAE": float(mean_absolute_error(y, pred)),
            "R2": float(r2_score(y, pred))}

def run_experiment(X, y, groups, cfg, output, models_override=None):
    os.makedirs(output, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    names = models_override or cfg.get("models", ["dummy","cart","ridge","svr","mlp"])
    # Wydzielony test. Przy grupach split po grupach, nie po oknach.
    indices = np.arange(len(y))
    if groups is not None and cfg.get("group_aware", True):
        print("Groups not None")
        unique = np.unique(groups)
        g_train, g_test = train_test_split(unique, test_size=cfg.get("test_size", .2),
                                            random_state=seed)
        train_idx = indices[np.isin(groups, g_train)]
        test_idx = indices[np.isin(groups, g_test)]
    else:
        train_idx, test_idx = train_test_split(indices, test_size=cfg.get("test_size", .2),
                                                random_state=seed)
    Xtr, Xte, ytr, yte = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    gtr = groups[train_idx] if groups is not None else None

    # Deterministyczna ekstrakcja nie estymuje parametrów; skalery i selekcja są w pipeline.
    Ftr, Fte = extract_basic(Xtr), extract_basic(Xte)

    if cfg.get("feature_selection", True):
        # Selekcja cech o zerowej wariancji.
        selector = VarianceThreshold(threshold=(.8 * (1 - .8)))
        n_before = Ftr.shape[1]

        Ftr = selector.fit_transform(Ftr)
        Fte = selector.transform(Fte)

        n_after = Ftr.shape[1]

        print(f"Liczba cech przed: {n_before}")
        print(f"Liczba cech po: {n_after}")
        print(f"Usunięto: {n_before - n_after}")

    cv_rows = []
    if gtr is not None and cfg.get("group_aware", True):
        n_splits = min(int(cfg.get("folds", 5)), len(np.unique(gtr)))
        splitter = GroupKFold(n_splits=n_splits)
        splits = splitter.split(Ftr, ytr, gtr)
    else:
        splitter = KFold(n_splits=int(cfg.get("folds", 5)), shuffle=True, random_state=seed)
        splits = splitter.split(Ftr, ytr)

    # Materiałujemy splity raz, aby każdy model otrzymał identyczne foldy.
    split_list = list(splits)

    for name in names:
        if name in DEEP:
            # CV DL jest kosztowne, ale każdy fold ma własny scaler i trening.
            for fold, (a,b) in enumerate(split_list):
                pred = fit_predict_deep(name, Xtr[a], ytr[a], Xtr[b],
                    epochs=int(cfg.get("epochs", 20)), batch_size=int(cfg.get("batch_size",64)),
                    lr=float(cfg.get("learning_rate",.001)), seed=seed+fold)
                cv_rows.append({"model":name,"fold":fold,**metrics(ytr[b],pred)})
            pred_test = fit_predict_deep(name, Xtr, ytr, Xte,
                epochs=int(cfg.get("epochs",20)), batch_size=int(cfg.get("batch_size",64)),
                lr=float(cfg.get("learning_rate",.001)), seed=seed)
        elif name == "multirocket":
            try:
                from aeon.transformations.collection.convolution_based import MultiRocket
                from sklearn.linear_model import RidgeCV
                # transform jest fitowany wyłącznie na treningowym foldzie
                for fold,(a,b) in enumerate(split_list):
                    transformer = MultiRocket(random_state=seed+fold)
                    A = transformer.fit_transform(Xtr[a])
                    B = transformer.transform(Xtr[b])
                    reg = RidgeCV(alphas=np.logspace(-3,3,7)).fit(A,ytr[a])
                    cv_rows.append({"model":name,"fold":fold,**metrics(ytr[b],reg.predict(B))})
                transformer = MultiRocket(random_state=seed)
                A = transformer.fit_transform(Xtr)
                B = transformer.transform(Xte)
                reg = RidgeCV(alphas=np.logspace(-3,3,7)).fit(A,ytr)
                pred_test = reg.predict(B)
            except Exception as e:
                warnings.warn(f"MultiRocket pominięty: {e}")
                continue
        else:
            for fold,(a,b) in enumerate(split_list):
                model = build_model(name, seed+fold)
                model.fit(Ftr[a],ytr[a])
                cv_rows.append({"model":name,"fold":fold,**metrics(ytr[b],model.predict(Ftr[b]))})
            model = build_model(name,seed)
            model.fit(Ftr,ytr)
            pred_test = model.predict(Fte)

        # Zapis testu tylko po zakończeniu CV dla danego modelu.
        test_m = metrics(yte,pred_test)
        pd.DataFrame([{"model":name,**test_m}]).to_csv(
            os.path.join(output,f"test_{name}.csv"),index=False)
        pd.DataFrame({"y_true":yte,"y_pred":pred_test}).to_csv(
            os.path.join(output,f"predictions_{name}.csv"),index=False)

    cv = pd.DataFrame(cv_rows)
    if not cv.empty:
        cv.to_csv(os.path.join(output,"metrics_cv.csv"),index=False)
        summary = cv.groupby("model")[["RMSE","MAE","R2"]].agg(["mean","std"])
        summary.to_csv(os.path.join(output,"metrics_summary.csv"))
    cfg_out = dict(cfg)
    cfg_out["models"] = names
    with open(os.path.join(output,"run_config.json"),"w",encoding="utf-8") as f:
        json.dump(cfg_out,f,indent=2,ensure_ascii=False)
    print("Zapisano wyniki w:", output)
    if not cv.empty: print(summary)
