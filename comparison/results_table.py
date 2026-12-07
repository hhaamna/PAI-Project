import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Puts every model's results in ONE table + two charts.

# Reads the CSV files the other scripts saved in report/:
#     baselines_<task>.csv   (kNN, SVM, Random Forest)   <- baselines.py
#     torch_mlp_<task>.csv   (PyTorch MLP, SGD + Adam)   <- torch_mlp.py
#     our_mlp_<task>.csv     (our engine)                <- will come from training/train.py
# Missing files are skipped, so this works even before every model is done.


TASK = "mnist"       # later: "chars" or "writers" for our own data
reportDir = Path(__file__).resolve().parent.parent / "report"
FILES = [f"baselines_{TASK}.csv", f"torch_mlp_{TASK}.csv", f"our_mlp_{TASK}.csv"]


def build_table():
    parts = []
    for name in FILES:
        path = reportDir / name
        if path.exists():
            parts.append(pd.read_csv(path))
        else:
            print(f"skipped (not found yet): {name}")

    if not parts:
        raise FileNotFoundError(f"no result files in {reportDir}, run the model scripts first")

    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values("accuracy", ascending=False).reset_index(drop=True)

    # how far is each model from the PyTorch reference (our engine should be close to 0)
    ref = table[table["model"].str.startswith("PyTorch MLP")]
    if not ref.empty:
        refAccuracy = ref["accuracy"].max()
        table["gap_to_pytorch"] = (table["accuracy"] - refAccuracy).round(4)
    return table


def draw_charts(table):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    ax1.barh(table["model"], table["accuracy"], color="rebeccapurple")
    ax1.set_xlabel("test accuracy")
    ax1.set_title(f"Accuracy ({TASK})")
    ax1.invert_yaxis()          # best model on top
    ax1.set_xlim(max(0, table["accuracy"].min() - 0.05), 1.0)
    for i, v in enumerate(table["accuracy"]):
        ax1.text(v, i, f" {v:.3f}", va="center")

    ax2.barh(table["model"], table["train_time_s"], color="pink")
    ax2.set_xlabel("training time (seconds)")
    ax2.set_title("Training time")
    ax2.invert_yaxis()
    ax2.set_yticklabels([])        # same order, no need to repeat names

    plt.tight_layout()
    plt.savefig(reportDir / f"results_{TASK}.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    table = build_table()
    print("\n", table.to_string(index=False))
    table.to_csv(reportDir / f"results_{TASK}.csv", index=False)
    draw_charts(table)
