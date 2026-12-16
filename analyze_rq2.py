import argparse
import glob
import os
import pandas as pd
import numpy as np


def aggregate_rq2(results_root, axis_col, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(results_root, "*", "metrics_5x2cv.csv")))
    if not files:
        raise FileNotFoundError(f"Nie znaleziono plików metrics_5x2cv.csv w {results_root}/*/")

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["run_name"] = os.path.basename(os.path.dirname(f))
        dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)

    # Tabela porównawcza dla 3 poziomów (np. used_channels lub used_length)
    summary = (
        full.groupby([axis_col, "family", "model"])
        .agg(
            Test_RMSE_mean=("RMSE", "mean"),
            Test_RMSE_std=("RMSE", "std"),
            Test_MAE_mean=("MAE", "mean"),
            Test_MAE_std=("MAE", "std"),
            Train_RMSE_mean=("train_RMSE", "mean"),
            Gen_Gap_RMSE_mean=("gen_gap_RMSE", "mean"),
            Gen_Ratio_RMSE_mean=("gen_ratio_RMSE", "mean"),
            Loss_Tail10_CV_mean=("loss_tail10_cv", "mean"),
            Loss_Spikes_total=("loss_spikes_count", "sum"),
            Fit_Time_s_mean=("fit_time_s", "mean")
        )
        .reset_index()
        .sort_values([axis_col, "Test_RMSE_mean"])
    )

    summary_path = os.path.join(out_dir, f"rq2_comparison_{axis_col}.csv")
    summary.to_csv(summary_path, index=False)

    # Tabela przestawna (Pivot) gotowa do wklejenia do pracy magisterskiej
    pivot_rmse = summary.pivot(index="model", columns=axis_col, values="Test_RMSE_mean")
    pivot_gap = summary.pivot(index="model", columns=axis_col, values="Gen_Gap_RMSE_mean")
    pivot_std = summary.pivot(index="model", columns=axis_col, values="Test_RMSE_std")

    pivot_rmse.to_csv(os.path.join(out_dir, f"pivot_test_RMSE_{axis_col}.csv"))
    pivot_gap.to_csv(os.path.join(out_dir, f"pivot_gen_gap_RMSE_{axis_col}.csv"))
    pivot_std.to_csv(os.path.join(out_dir, f"pivot_fold_std_RMSE_{axis_col}.csv"))

    print(f"=== Zestawienie RQ2 ({axis_col}) ===")
    print(summary.to_string(index=False))
    print(f"\nZapisano tabele zbiorcze w: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agregacja wyników RQ2 (2A i 2B)")
    parser.add_argument("--results_dir", required=True, help="Folder nadrzędny z wynikami 3 przebiegów (np. results_rq2a)")
    parser.add_argument("--axis", choices=["used_channels", "used_length"], required=True, help="Oś porównania: used_channels (2A) lub used_length (2B)")
    parser.add_argument("--out", default="rq2_summary", help="Folder wyjściowy dla tabel zbiorczych")
    args = parser.parse_args()
    aggregate_rq2(args.results_dir, args.axis, args.out)
