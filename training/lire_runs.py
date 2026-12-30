"""Partie 3 : lit et compare les runs enregistrés."""
import mlflow

from mlflow_config import EXPERIMENT, setup_mlflow


def main():
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string="metrics.val_f1 > 0",
                              order_by=["metrics.val_f1 DESC"])
    if runs.empty:
        print("Aucun run : lancez d'abord training/train_mlflow.py")
        return
    cols = ["tags.mlflow.runName", "params.threshold", "metrics.val_f1",
            "metrics.val_roc_auc", "metrics.val_precision",
            "metrics.val_recall"]
    print(runs[cols].to_string(index=False))
    best = runs.iloc[0]
    print(f"\nMeilleur run : {best['tags.mlflow.runName']} ({best['run_id']})")


if __name__ == "__main__":
    main()
