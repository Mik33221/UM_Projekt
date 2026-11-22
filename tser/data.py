import numpy as np

from .data_parser import load_from_tsfile_to_dataframe


def load_dataset(path):
    path = str(path)

    if path.endswith(".npz"):
        return load_npz(path)

    elif path.endswith(".ts"):
        return load_ts(path)

    else:
        raise ValueError(f"Nieobsługiwany format: {path}")

def _nested_to_numpy(df):
    """DataFrame szeregów (n_samples x n_channels) -> (n, channels, time)."""
    n_samples, n_channels = df.shape
    if n_samples == 0 or n_channels == 0:
        raise ValueError("Plik .ts nie zawiera szeregów.")

    lengths = [len(series) for col in df.columns for series in df[col]]
    if min(lengths) == 0:
        raise ValueError("Plik .ts zawiera pusty kanał.")
    length = lengths[0]
    if any(n != length for n in lengths):
        raise ValueError(
            "Szeregi mają różną długość. Eksperyment wymaga wspólnej długości czasu."
        )

    X = np.empty((n_samples, n_channels, length), dtype=np.float32)
    for c, col in enumerate(df.columns):
        for i, series in enumerate(df[col]):
            X[i, c] = np.asarray(series.to_numpy(), dtype=np.float32)
    return X

def load_ts(path):
    """
    Loader regresyjnych plików .ts (z timestampami lub bez).

    Parser zwraca zagnieżdżony DataFrame; tutaj jest on zamieniany na tablicę
    oczekiwaną przez eksperyment.

    Returns:
        X: (n_samples, n_channels, time_steps)
        y: (n_samples,)
        groups: None
    """
    loaded = load_from_tsfile_to_dataframe(path)
    if not isinstance(loaded, tuple):
        raise ValueError(
            "Plik .ts nie zawiera etykiety regresyjnej (@targetlabel)."
        )

    df, y = loaded
    X = _nested_to_numpy(df)
    y = np.asarray(y, dtype=np.float32).reshape(-1)

    if len(X) != len(y):
        raise ValueError("Liczba szeregów i etykiet jest różna.")

    return X, y, None

def load_npz(path):
    z = np.load(path, allow_pickle=True)
    if "X" not in z or "y" not in z:
        raise ValueError("NPZ musi zawierać tablice X i y.")
    X = np.asarray(z["X"], dtype=np.float32)
    y = np.asarray(z["y"], dtype=np.float32).reshape(-1)
    groups = np.asarray(z["groups"]) if "groups" in z else None
    if X.ndim != 3:
        raise ValueError(f"X musi mieć kształt (n, channels, time), otrzymano {X.shape}")
    if len(X) != len(y):
        raise ValueError("Liczba szeregów i etykiet y jest różna.")
    if groups is not None and len(groups) != len(y):
        raise ValueError("Liczba identyfikatorów groups jest różna od y.")
    return X, y, groups

def make_synthetic(n=600, channels=3, length=200, seed=42, grouped=True):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, length, dtype=np.float32)
    X = np.zeros((n, channels, length), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    groups = np.arange(n) // 5 if grouped else None
    for i in range(n):
        amp = rng.uniform(0.5, 3.0)
        freq = rng.uniform(2.0, 10.0)
        phase = rng.uniform(-np.pi, np.pi)
        X[i, 0] = amp*np.sin(2*np.pi*freq*t + phase) + rng.normal(0, .15, length)
        if channels > 1:
            X[i, 1] = .5*amp*np.cos(2*np.pi*freq*2*t) + rng.normal(0, .15, length)
        if channels > 2:
            pos = rng.integers(length//4, 3*length//4)
            X[i, 2] = np.exp(-((np.arange(length)-pos)/10)**2)*amp + rng.normal(0, .1, length)
        for c in range(3, channels):
            X[i, c] = rng.normal(0, 1, length)
        pulse = np.max(X[i, 2]) if channels > 2 else 0
        y[i] = 2*amp + .3*freq + .5*pulse + rng.normal(0, .2)
    return X, y, groups
