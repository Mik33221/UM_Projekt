# TSER Research Workflow

Modularny szkielet eksperymentalny do badań **Time Series Extrinsic Regression (TSER)**. Projekt obejmuje: dane wielokanałowe, podział bez wycieku danych (5x2 CV oraz test istotności statystycznej F Diettericha), ekstrakcję cech (`basic`, `catch22`, `tsfresh`), modele tabelaryczne i GBDT, metody konwolucyjne i interwałowe (`MultiRocket`, `QUANT`), modele PyTorch (`CNN`, `BiGRU+Attention`, `PatchTransformer`, `PatchTST`, `InceptionTime`), metryki, zapisywanie wyników i konfigurację eksperymentów.

---

## 1. Instalacja

Python 3.10+ (zalecany osobny `venv`):

```bash
python -m venv .venv
```

Aktywacja środowiska i instalacja zależności:

```bash
# Linux/macOS:
source .venv/bin/activate

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

Pakiety opcjonalne:
- `python -m pip install aeon` – `MultiRocket`, `QUANT` oraz wrappery ekstrakcji cech (`Catch22`, `TSFresh`).
- `python -m pip install pycatch22` – wymagane przez `aeon` dla cech `catch22_*`.
- `python -m pip install tsfresh` – wymagane przez `aeon` dla cech `tsfresh_*`.
- `python -m pip install lightgbm catboost` – modele GBDT (`lightgbm`, `catboost`, `catch22_lgbm`, `catch22_catboost`, `tsfresh_lgbm`, `tsfresh_catboost`).
- `python -m pip install optuna mlflow` – strojenie hiperparametrów i tracking.

---

## 2. Format danych

Najprostszy format wejściowy to NPZ:

```python
import numpy as np

np.savez_compressed(
    "data/my_dataset.npz",
    X=X,             # float: (n_samples, n_channels, n_timestamps)
    y=y,             # float: (n_samples,)
    groups=groups    # opcjonalne: (n_samples,), np. ID pacjenta/urządzenia
)
```

Jeśli `groups` nie istnieje, używany jest podział losowy. Jeżeli okna pochodzą od tych samych osób/urządzeń, koniecznie dostarcz `groups`.

---

## 3. Uruchomienie

Demo na danych syntetycznych:

```bash
python run_experiment.py --config configs/demo.json --output results/demo
```

Własny zbiór:

```bash
python run_experiment.py --data data/AppliancesEnergy_TRAIN.ts --config configs/research.json --output results/my_runAppliancesEnergy_TRAIN
```
```bash
python run_experiment.py --data data/BIDMC32HR_TRAIN.ts --config configs/research1.json --output results/my_runBIDMC32HR_TRAIN
```

Wybrane modele tabelaryczne, GBDT (z cechami `basic`, `catch22` lub `tsfresh`) oraz `MultiRocket` / `QUANT`:

```bash
python run_experiment.py --data data/my_dataset.npz --models cart,ridge,svr,mlp,lightgbm,catboost,catch22_lgbm,catch22_catboost,tsfresh_lgbm,tsfresh_catboost,multirocket,quant
```

Modele głębokie (wymagają PyTorch):

```bash
python run_experiment.py --data data/my_dataset.npz --models cnn,bigru_attention,patch_transformer,patchtst,inceptiontime --epochs 30
```

---

## 4. Zasady metodologiczne

- Eksperymenty wykorzystują walidację krzyżową **5x2 CV** (5 powtórzeń 2-krotnego podziału w obu kierunkach, łącznie 10 podziałów) wraz z parowanym **F-testem Diettericha** (`5x2cv_F_test_RMSE.csv`, `5x2cv_F_test_MAE.csv`).
- Skalowanie i selekcja cech (`VarianceThreshold`) są dopasowywane wyłącznie na zbiorze treningowym wewnątrz każdego podziału, bez wycieku danych.
- Dla danych grupowych należy zadbać o rozdzielność podmiotów pomiędzy zbiorami; przy danych z porządkiem czasowym lub zmianą rozkładu w czasie zamiast losowego splitu należy zastosować split chronologiczny.
- Dla porównania różnych zbiorów raportuj `RMSE`, `MAE` i `R²` osobno dla każdego zbioru.

---

## 5. Modele i ograniczenia

- `dummy`, `cart`, `ridge`, `svr`, `mlp`: modele `scikit-learn` na bazowych cechach statystycznych, widmowych (FFT) i autokorelacji (ACF).
- `lightgbm`, `catboost`: modele GBDT na cechach bazowych (`extract_basic`).
- `catch22_lgbm`, `catch22_catboost`: modele GBDT trenowane na 24 cechach kanonicznych `catch22` (`catch24=True`).
- `tsfresh_lgbm`, `tsfresh_catboost`: modele GBDT trenowane na cechach `tsfresh` (domyślnie zestaw `efficient`, konfigurowalny przez `tsfresh_mode`).
- `multirocket`: transformacja konwolucyjna `MultiRocket` (`aeon`) połączona z regresją grzbietową `RidgeCV`.
- `quant`: regresor interwałowy oparty na kwantylach (`QUANTRegressor` z biblioteki `aeon`).
- `cnn`, `bigru_attention`, `patch_transformer`: lekkie modele referencyjne PyTorch (`patch_transformer` miesza kanały i stosuje nienakładające się patche).
- `patchtst`: architektura *channel-independent* PatchTST w PyTorch z nakładającym się krokiem (`stride`) oraz normalizacją per instancja (RevIN-style).
- `inceptiontime`: wieloskalowa sieć konwolucyjna 1D (`InceptionTimeRegressor` w PyTorch) z połączeniami rezydualnymi co 3 bloki Inception.

---

## 6. Wyniki

Każde uruchomienie zapisuje w katalogu wyjściowym:
- `metrics_5x2cv.csv` – wyniki (`RMSE`, `MAE`, `R2`) dla wszystkich 10 podziałów (5 powtórzeń × 2 kierunki),
- `metrics_summary.csv` – średnia i odchylenie standardowe metryk dla każdego modelu,
- `5x2cv_F_test_RMSE.csv` oraz `5x2cv_F_test_MAE.csv` – wyniki testu istotności statystycznej Diettericha dla wszystkich par modeli,
- `run_config.json` – zapisaną konfigurację uruchomienia i listę pomyślnie wytrenowanych modeli.

---

## 7. Rozszerzanie

- Nowy ekstraktor cech dodaj w `tser/features.py` (np. obok `extract_basic`, `extract_catch22`, `extract_tsfresh`).
- Nowy model cechowy zarejestruj w `build_model()` w pliku `tser/models.py`.
- Nowy model sekwencyjny PyTorch dodaj w `tser/deep_models.py` i dopisz jego nazwę do zbioru `DEEP` w `tser/experiment.py`.
- Dla nowego formatu zbioru przygotuj plik `.npz` albo dodaj adapter w `tser/data.py`.