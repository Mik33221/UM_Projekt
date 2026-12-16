import os
import subprocess
import sys
import time

# Wyciszenie zbędnych logów TensorFlow / oneDNN przed startem procesów
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Ścieżki do zbiorów danych 
DATA_2A = "data/AppliancesEnergy_TRAIN.ts"  # zbiór wielokanałowy (C=24)
DATA_2B = "data/BIDMC32HR_TEST.ts"          # zbiór długosekwencyjny (L=4000)

RUNS = [
    # --- 2A: Ablacja liczby kanałów (bardzo mała część -> część -> całość) ---
    ("2A: Kanały - (4/24)", DATA_2A, "configs/rq2a_channels_tiny.json", "results_rq2a/01_tiny"),
    ("2A: Kanały - (12/24)",      DATA_2A, "configs/rq2a_channels_partial.json", "results_rq2a/02_partial"),
    ("2A: Kanały - (24/24)",    DATA_2A, "configs/rq2a_channels_full.json", "results_rq2a/03_full"),

    # --- 2B: Ablacja długości sekwencji (bardzo mała część -> część -> całość) ---
    ("2B: Długość - (600/4000)", DATA_2B, "configs/rq2b_length_tiny.json", "results_rq2b/01_tiny"),
    ("2B: Długość - (2000/4000)",     DATA_2B, "configs/rq2b_length_partial.json", "results_rq2b/02_partial"),
    ("2B: Długość - (4000/4000)",    DATA_2B, "configs/rq2b_length_full.json", "results_rq2b/03_full"),
]

SUMMARIES = [
    ("Podsumowanie 2A (Kanały)",  "results_rq2a", "used_channels", "summary_rq2a"),
    ("Podsumowanie 2B (Długość)", "results_rq2b", "used_length",   "summary_rq2b"),
]


def run_step(title, cmd):
    print(f"\n{'=' * 70}")
    print(f"START: {title}")
    print(f"KOMENDA: {' '.join(cmd)}")
    print(f"{'=' * 70}\n")
    t0 = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[BŁĄD] Krok '{title}' zakończył się kodem {result.returncode} (po {elapsed:.1f} s).")
        sys.exit(result.returncode)
    print(f"\n[OK] Zakończono '{title}' w {elapsed:.1f} s.")


def main():
    python_exe = sys.executable  # Używa aktywnego interpretera z .venv
    total_t0 = time.time()

    # 1. Uruchomienie wszystkich 6 konfiguracji eksperymentalnych
    for title, data_path, cfg_path, out_dir in RUNS:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Brak pliku danych: {data_path}")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Brak pliku konfiguracyjnego: {cfg_path}")

        cmd = [
            python_exe, "run_experiment.py",
            "--data", data_path,
            "--config", cfg_path,
            "--output", out_dir
        ]
        run_step(title, cmd)

    # 2. Agregacja wyników i wygenerowanie tabel porównawczych (mała część vs część vs całość)
    for title, res_dir, axis, summary_out in SUMMARIES:
        cmd = [
            python_exe, "analyze_rq2.py",
            "--results_dir", res_dir,
            "--axis", axis,
            "--out", summary_out
        ]
        run_step(title, cmd)

    print(f"\n{'=' * 70}")
    print(f"WSZYSTKIE EKSPERYMENTY RQ2 ZAKOŃCZONE POMYŚLNIE W {(time.time() - total_t0) / 60:.1f} MIN!")
    print("Wyniki zbiorcze zapisano w folderach: summary_rq2a/ oraz summary_rq2b/")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
