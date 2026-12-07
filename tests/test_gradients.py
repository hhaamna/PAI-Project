import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "from engine import ..." works from inside tests/

import numpy as np
import torch
import torch.nn.functional as F
from engine import Tensor, MLP, cross_entropy, SGD, Adam

# GRADIENT CHECK: our engine vs PyTorch
# Both get the SAME numbers (float64, identical weights/inputs/labels). If our backward rules are right,
# every gradient must match PyTorch's. We test each operation alone first, so if the full network fails
# we know exactly which operation is wrong.
#
# Run from the project folder:   python tests/test_gradients.py
# (it also works with pytest:    python -m pytest tests -v)

TOL = 1e-5            # target from the proposal: relative difference below about 1e-5
rng = np.random.default_rng(0)


def rel_diff(a, b):
    # largest difference, scaled by how big the numbers are
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.abs(a - b).max() / (np.abs(a).max() + np.abs(b).max() + 1e-12)


def check(ours, theirs, label):
    d = rel_diff(ours, theirs)
    print(f"      {label:<12} relative diff = {d:.2e}")
    assert d < TOL, f"{label}: difference {d:.2e} is above {TOL}"


def tt(arr):
    # numpy -> torch float64 tensor that tracks gradients
    return torch.tensor(np.asarray(arr), dtype=torch.float64, requires_grad=True)


def compare_op(engine_fn, torch_fn, *arrays):
    # run one operation in both libraries. The result is multiplied by random numbers and summed to ONE
    # number (the "loss"), so every output element gets a different gradient (a stricter test than all-ones)
    mine = [Tensor(a) for a in arrays]
    out = engine_fn(*mine)
    c = np.asarray(rng.standard_normal(out.data.shape))
    loss = (out * Tensor(c)).sum()
    loss.backward()

    theirs = [tt(a) for a in arrays]
    t_loss = (torch_fn(*theirs) * torch.tensor(c)).sum()
    t_loss.backward()

    check(loss.data, t_loss.item(), "loss value")
    for i, (m, t) in enumerate(zip(mine, theirs)):
        check(m.grad, t.grad.numpy(), f"grad input {i}")


# one operation at a time 

def test_add():
    compare_op(lambda a, b: a + b, lambda a, b: a + b, rng.standard_normal((3, 4)), rng.standard_normal((3, 4)))

def test_add_broadcast():
    # bias (4,) added to every row of (5, 4): its gradient must be summed over the batch (unbroadcast)
    compare_op(lambda a, b: a + b, lambda a, b: a + b, rng.standard_normal((5, 4)), rng.standard_normal(4))

def test_mul():
    compare_op(lambda a, b: a * b, lambda a, b: a * b, rng.standard_normal((3, 4)), rng.standard_normal((3, 4)))

def test_mul_broadcast():
    compare_op(lambda a, b: a * b, lambda a, b: a * b, rng.standard_normal((5, 4)), rng.standard_normal(4))

def test_matmul():
    compare_op(lambda a, b: a @ b, lambda a, b: a @ b, rng.standard_normal((5, 3)), rng.standard_normal((3, 4)))

def test_relu():
    compare_op(lambda a: a.relu(), lambda a: torch.relu(a), rng.standard_normal((6, 5)))

def test_sum():
    compare_op(lambda a: a.sum(), lambda a: a.sum(), rng.standard_normal((3, 4)))

def test_subtract_and_negate():
    compare_op(lambda a, b: -(a - b), lambda a, b: -(a - b), rng.standard_normal((3, 4)), rng.standard_normal((3, 4)))

def test_value_used_twice():
    # x is used in two places, so its gradient must add both paths (the += rule). d(x*x + x)/dx = 2x + 1
    compare_op(lambda a: a * a + a, lambda a: a * a + a, rng.standard_normal((4, 3)))


# loss 

def test_cross_entropy():
    logits, y = rng.standard_normal((8, 5)), rng.integers(0, 5, 8)
    mine = Tensor(logits)
    loss = cross_entropy(mine, y)
    loss.backward()
    theirs = tt(logits)
    t_loss = F.cross_entropy(theirs, torch.tensor(y))
    t_loss.backward()
    check(loss.data, t_loss.item(), "loss value")
    check(mine.grad, theirs.grad.numpy(), "grad logits")

def test_cross_entropy_huge_scores():
    # scores of +-500 would overflow a naive exp(); the log-sum-exp trick must keep this stable
    logits, y = rng.standard_normal((8, 5)) * 500, rng.integers(0, 5, 8)
    mine = Tensor(logits)
    loss = cross_entropy(mine, y)
    loss.backward()
    theirs = tt(logits)
    t_loss = F.cross_entropy(theirs, torch.tensor(y))
    t_loss.backward()
    assert np.isfinite(loss.data) and np.isfinite(mine.grad).all()
    check(loss.data, t_loss.item(), "loss value")
    check(mine.grad, theirs.grad.numpy(), "grad logits")


# the whole network (the key deliverable) 

def make_data(batch=16, n_in=20, n_hidden=12, n_out=5):
    return (rng.standard_normal((batch, n_in)), rng.integers(0, n_out, batch),
            rng.standard_normal((n_in, n_hidden)) * 0.3, rng.standard_normal(n_hidden) * 0.1,
            rng.standard_normal((n_hidden, n_out)) * 0.3, rng.standard_normal(n_out) * 0.1)

def test_full_network():
    x, y, W1, b1, W2, b2 = make_data()

    # our engine: Linear -> ReLU -> Linear -> cross-entropy, with the weights overwritten by the shared ones
    net = MLP(x.shape[1], W1.shape[1], W2.shape[1])
    net.layers[0].W.data[...], net.layers[0].b.data[...] = W1, b1
    net.layers[2].W.data[...], net.layers[2].b.data[...] = W2, b2
    mine_x = Tensor(x)
    loss = cross_entropy(net(mine_x), y)
    loss.backward()

    # PyTorch: exactly the same network
    tx, tW1, tb1, tW2, tb2 = tt(x), tt(W1), tt(b1), tt(W2), tt(b2)
    t_loss = F.cross_entropy(torch.relu(tx @ tW1 + tb1) @ tW2 + tb2, torch.tensor(y))
    t_loss.backward()

    check(loss.data, t_loss.item(), "loss value")
    check(net.layers[0].W.grad, tW1.grad.numpy(), "grad W1")
    check(net.layers[0].b.grad, tb1.grad.numpy(), "grad b1")
    check(net.layers[2].W.grad, tW2.grad.numpy(), "grad W2")
    check(net.layers[2].b.grad, tb2.grad.numpy(), "grad b2")
    check(mine_x.grad, tx.grad.numpy(), "grad input")

def test_numerical_gradient():
    # a second, library-free check: nudge each weight by a tiny amount and measure the loss change
    # (loss(w+e) - loss(w-e)) / 2e  is the definition of a slope. It should match our backprop.
    x, y, W1, b1, W2, b2 = make_data(batch=5, n_in=6, n_hidden=4, n_out=3)
    net = MLP(6, 4, 3)
    net.layers[0].W.data[...], net.layers[0].b.data[...] = W1, b1
    net.layers[2].W.data[...], net.layers[2].b.data[...] = W2, b2
    net.zero_grad()
    cross_entropy(net(x), y).backward()
    for p in net.parameters():
        numeric = np.zeros_like(p.data)
        for idx in np.ndindex(*p.data.shape):
            old, e = p.data[idx], 1e-6
            p.data[idx] = old + e; up = cross_entropy(net(x), y).data
            p.data[idx] = old - e; down = cross_entropy(net(x), y).data
            p.data[idx] = old
            numeric[idx] = (up - down) / (2 * e)
        check(p.grad, numeric, f"numeric {p.data.shape}")


# optimizers (a few steps vs torch.optim) 

def run_optimizer_test(OurOpt, torch_opt_fn, **kw):
    x, y, W1, b1, W2, b2 = make_data()
    net = MLP(x.shape[1], W1.shape[1], W2.shape[1])
    net.layers[0].W.data[...], net.layers[0].b.data[...] = W1, b1
    net.layers[2].W.data[...], net.layers[2].b.data[...] = W2, b2
    ours = OurOpt(net.parameters(), **kw)

    tW1, tb1, tW2, tb2 = tt(W1), tt(b1), tt(W2), tt(b2)
    theirs = torch_opt_fn([tW1, tb1, tW2, tb2], **kw)

    for _ in range(5):                                   # 5 training steps in each library
        ours.zero_grad()
        cross_entropy(net(x), y).backward()
        ours.step()

        theirs.zero_grad()
        F.cross_entropy(torch.relu(tt_x(x) @ tW1 + tb1) @ tW2 + tb2, torch.tensor(y)).backward()
        theirs.step()

    check(net.layers[0].W.data, tW1.detach().numpy(), "W1 after 5")
    check(net.layers[0].b.data, tb1.detach().numpy(), "b1 after 5")
    check(net.layers[2].W.data, tW2.detach().numpy(), "W2 after 5")
    check(net.layers[2].b.data, tb2.detach().numpy(), "b2 after 5")

def tt_x(x):
    return torch.tensor(x, dtype=torch.float64)

def test_sgd_matches_torch():
    run_optimizer_test(SGD, torch.optim.SGD, lr=0.1)

def test_adam_matches_torch():
    run_optimizer_test(Adam, torch.optim.Adam, lr=0.01)


# runner (so "python tests/test_gradients.py" prints a summary) 

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    # keep the order they are written in the file, not alphabetical
    tests.sort(key=lambda t: t[1].__code__.co_firstlineno)
    passed = 0
    for name, fn in tests:
        print(f"\n{name}")
        try:
            fn()
            print("   PASS")
            passed += 1
        except AssertionError as e:
            print("   FAIL:", e)
    print(f"\n{passed}/{len(tests)} tests passed")
    sys.exit(0 if passed == len(tests) else 1)
