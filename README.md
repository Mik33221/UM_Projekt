# TSER Research Workflow

Modularny szkielet eksperymentalny do badań Time Series Extrinsic Regression (TSER).
Projekt obejmuje: dane wielokanałowe, podział bez wycieku danych, ekstrakcję cech,
modele tabelaryczne, MultiRocket (opcjonalnie), modele PyTorch, metryki, zapisywanie
wyników i konfigurację eksperymentów.

## 1. Instalacja

Python 3.10+ (zalecany osobny venv):

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

Pakiety opcjonalne:
- `pip install aeon` – MultiRocket (API zależy od wersji aeon; sprawdź komunikat CLI).
- `pip install tsfresh` – rozbudowana ekstrakcja cech tsfresh.
- `pip install pycatch22` – cechy catch22.
- `pip install lightgbm catboost` – dodatkowe modele GBDT.
- `pip install optuna mlflow` – strojenie i tracking.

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

Jeśli `groups` nie istnieje, używany jest podział losowy. Jeżeli okna pochodzą
od tych samych osób/urządzeń, koniecznie dostarcz `groups`.

## 3. Uruchomienie

Demo na danych syntetycznych:

```bash
python run_experiment.py --config configs/demo.json --output results/demo
```

Własny zbiór:

```bash
python run_experiment.py --data data/AppliancesEnergy_TRAIN.ts --config configs/research.json --output results/my_runAppliancesEnergy_TRAIN
```

Można też podać własny seed, liczbę foldów i listę modeli:

```bash
python run_experiment.py --data data/my_dataset.npz --models cart,mlp,svr,ridge,lightgbm,catboost,multirocket --folds 5
```

Modele DL (wymagają PyTorch):

```bash
python run_experiment.py --data data/my_dataset.npz --models cnn,bigru_attention,patch_transformer --epochs 30
```

## 4. Zasady metodologiczne

- Podział train/test wykonywany jest przed uczeniem.
- Normalizacja jest dopasowywana wyłącznie na treningu.
- Selekcja cech jest częścią pipeline'u, więc w CV jest uczona osobno w każdym foldzie.
- Dla danych grupowych używany jest GroupKFold; żaden podmiot nie trafia do więcej
  niż jednego foldu.
- Wynik testowy należy raportować tylko raz, po wyborze modelu na podstawie CV.
- Dla porównania różnych zbiorów raportuj RMSE, MAE i R² osobno dla każdego zbioru.
- Powtarzaj eksperymenty dla kilku seedów, jeżeli rozmiar danych na to pozwala.

Uwaga: demo jest szkieletem badawczym, a nie gwarancją odtworzenia wyników publikacji.
Przy danych z porządkiem czasowym lub zmianą rozkładu w czasie zamiast losowego splitu
należy zastosować split chronologiczny. GroupKFold nie zastępuje walidacji czasowej.

## 5. Modele i ograniczenia

- `cart`, `ridge`, `svr`, `mlp`: scikit-learn na cechach statystycznych, FFT i ACF.
- `lightgbm`, `catboost`: opcjonalne biblioteki GBDT.
- `multirocket`: opcjonalna implementacja aeon. Wymaga zgodności API z zainstalowaną wersją.
- `cnn`, `bigru_attention`, `patch_transformer`: lekkie modele referencyjne PyTorch.
  Patch Transformer jest prostą architekturą patch-based do eksperymentów, nie pełną
  reprodukcją wszystkich wariantów PatchTST z publikacji.

## 6. Wyniki

Każde uruchomienie zapisuje:
- `metrics_cv.csv` – wyniki foldów,
- `metrics_summary.csv` – średnia i odchylenie standardowe metryk,
- `test_metrics.json` – końcowy wynik na zbiorze testowym,
- `predictions_test.csv` – wartości prawdziwe i przewidywane,
- `run_config.json` – konfigurację uruchomienia.

## 7. Rozszerzanie

Nowy ekstraktor dodaj w `tser/features.py`, a nowy model cechowy w `tser/models.py`.
Nowy model sekwencyjny dodaj w `tser/deep_models.py` i zarejestruj w `tser/experiment.py`.
Dla nowego zbioru przygotuj NPZ albo dodaj adapter w `tser/data.py`.
