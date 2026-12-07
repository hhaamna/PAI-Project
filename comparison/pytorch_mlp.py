import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from baselines import load_mnist, outDir, SEED    # same data + same metrics as the other models

# The idea is to have a trusted answer to compare with so we use ready to use pytorch - mlp
# if the results are very close ... our engine works perfectly. huge gape in results -> there is a bug in our scratch engine
# grad check proves our grad are correct
# reference MLP proves our whole training works: forward pass, loss, optimizer, and the loop together

EPOCHS = 20          # how many times the network sees the whole training set
BATCH_SIZE = 64      # images per update step
HIDDEN = 128         # neurons in the middle layer
LEARNING_RATES = {"SGD": 0.1, "Adam": 0.001}


def train_torch_mlp(X_train, y_train, X_test, y_test, optimizerName):
    torch.manual_seed(SEED)     # same start weights every run

    # numpy -> torch tensors
    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)     # labels must be whole numbers
    Xte = torch.tensor(X_test, dtype=torch.float32)
    numClasses = int(max(y_train.max(), y_test.max())) + 1    # 10 for MNIST, 36 for our characters

    # network
    model = nn.Sequential(
        nn.Linear(784, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, numClasses),
    )

    # loss + optimizer
    lossFunction = nn.CrossEntropyLoss()
    if optimizerName == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATES["SGD"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATES["Adam"])

    # training loop
    losses = []
    t0 = time.time()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(Xtr))  # shuffle every epoch
        epochLoss = 0.0
        for start in range(0, len(Xtr), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            xb, yb = Xtr[idx], ytr[idx]

            optimizer.zero_grad()    # clear old gradients
            out = model(xb)     # forward pass
            loss = lossFunction(out, yb)     # how wrong
            loss.backward()      # backward pass (autograd)
            optimizer.step()    # nudge the weights

            epochLoss += loss.item() * len(idx)
        losses.append(epochLoss / len(Xtr))
        print(f"{optimizerName} epoch {epoch + 1}/{EPOCHS}  loss {losses[-1]:.4f}")
    trainTime = time.time() - t0

    # test on imag the network never trained on
    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(dim=1).numpy()   # biggest score = predicted class

    acc = accuracy_score(y_test, pred)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    row = {"model": f"PyTorch MLP ({optimizerName})", "accuracy": round(acc, 4), "precision": round(p, 4),
           "recall": round(r, 4), "f1": round(f1, 4), "train_time_s": round(trainTime, 1)}
    return row, losses


#guard means importing this file no longer starts training by accident
if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_mnist()
    print("train:", Xtr.shape, "test:", Xte.shape)

    rows, allLosses = [], {}
    for name in ["SGD", "Adam"]:
        row, losses = train_torch_mlp(Xtr, ytr, Xte, yte, name)
        rows.append(row)
        allLosses[name] = losses

    results = pd.DataFrame(rows)
    print("\n", results.to_string(index=False))
    outDir.mkdir(parents=True, exist_ok=True)
    results.to_csv(outDir / "torch_mlp_mnist.csv", index=False)

    # loss curve: which optimizer learns faster / smoother
    for name, losses in allLosses.items():
        plt.plot(range(1, EPOCHS + 1), losses, label=name)
    plt.xlabel("epoch"); plt.ylabel("training loss"); plt.legend(); plt.title("PyTorch MLP on MNIST")
    plt.savefig(outDir / "torch_mlp_loss.png", dpi=120)
    plt.show()