import argparse, json
from tser.data import load_dataset, make_synthetic
from tser.experiment import run_experiment

def main():
    p = argparse.ArgumentParser(description="TSER research workflow")
    p.add_argument("--data", default=None, help="Ścieżka do pliku .npz albo .ts")
    p.add_argument("--config", default="configs/demo.json")
    p.add_argument("--output", default="results/run")
    p.add_argument("--models", default=None, help="Lista oddzielona przecinkami")
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    args = p.parse_args()
    with open(args.config,encoding="utf-8") as f: cfg=json.load(f)
    if args.folds: cfg["folds"]=args.folds
    if args.epochs: cfg["epochs"]=args.epochs
    if args.data:
        X,y,groups=load_dataset(args.data)
        print(f"Wczytano {args.data}: X{tuple(X.shape)}, y{tuple(y.shape)}")
    else:
        X,y,groups=make_synthetic(seed=cfg.get("seed",42))
        print("Używam danych syntetycznych. Dla badań użyj --data plik.npz")
    models=args.models.split(",") if args.models else None
    run_experiment(X,y,groups,cfg,args.output,models)

if __name__ == "__main__": main()
