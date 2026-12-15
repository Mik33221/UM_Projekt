import numpy as np
from scipy.stats import skew, kurtosis

def _safe(v):
    return float(v) if np.isfinite(v) else 0.0

def _one_channel(x):
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    f = [
        np.mean(x), np.std(x), np.min(x), np.max(x), np.median(x),
        np.ptp(x), np.sqrt(np.mean(x*x)), _safe(skew(x)),
        _safe(kurtosis(x))
    ]
    # FFT: cechy widma jednostronnego; pomijamy DC
    spec = np.abs(np.fft.rfft(x))[1:]
    if len(spec) == 0:
        spec = np.zeros(1)
    freqs = np.fft.rfftfreq(len(x))[1:]
    power = spec**2
    f += [
        np.mean(spec), np.std(spec), np.max(spec),
        np.sum(power), float(freqs[np.argmax(spec)]) if len(freqs) else 0.0,
        float(np.sum(freqs*power)/(np.sum(power)+1e-12))
    ]
    # ACF dla kilku opóźnień, normalizowana przez wariancję/energię
    z = x - np.mean(x)
    denom = np.dot(z, z) + 1e-12
    for lag in (1, 2, 5, 10, 20, 50):
        f.append(float(np.dot(z[:-lag], z[lag:])/denom) if len(z) > lag else 0.0)
    return [_safe(v) for v in f]

def extract_basic(X):
    """Deterministyczna ekstrakcja cech; nie uczy parametrów na całym zbiorze."""
    return np.asarray([[v for ch in sample for v in _one_channel(ch)] for sample in X],
                      dtype=np.float32)
def extract_catch22(X):
    """Ekstrakcja 24 cech catch22 (wraz ze średnią i odchyleniem standardowym)."""
    from aeon.transformations.collection.feature_based import Catch22
    X_clean = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0)
    transformer = Catch22(catch24=True, replace_nans=True)
    F = transformer.fit_transform(X_clean)
    return np.nan_to_num(np.asarray(F, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_tsfresh(X, mode="efficient"):
    """Ekstrakcja cech tsfresh (domyślnie zestaw 'efficient')."""
    from aeon.transformations.collection.feature_based import TSFresh
    X_clean = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0)
    transformer = TSFresh(
        default_fc_parameters=mode,
        show_warnings=False,
        disable_progressbar=True,
        n_jobs=4,
    )
    F = transformer.fit_transform(X_clean)
    return np.nan_to_num(np.asarray(F, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def feature_names(n_channels):
    base = ["mean","std","min","max","median","range","rms","skew","kurtosis",
            "fft_mean","fft_std","fft_max","spectral_energy","dominant_freq",
            "spectral_centroid","acf_1","acf_2","acf_5","acf_10","acf_20","acf_50"]
    return [f"ch{c}_{name}" for c in range(n_channels) for name in base]
