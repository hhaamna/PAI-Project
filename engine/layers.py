import numpy as np
from .tensor import Tensor

class Linear:
    # computes x @ W + b.   x: (batch, in)   W: (in, out)   b: (out,)
    def __init__(self, n_in, n_out, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        # He initialization: random numbers scaled by sqrt(2/n_in), suits ReLU networks
        self.W = Tensor(rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in))
        self.b = Tensor(np.zeros(n_out))

    def __call__(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]


class ReLU:
    def __call__(self, x):
        return x.relu()

    def parameters(self):
        return []


class MLP:
    # Linear(n_in -> n_hidden) -> ReLU -> Linear(n_hidden -> n_out)
    def __init__(self, n_in=784, n_hidden=128, n_out=10, seed=0):
        rng = np.random.default_rng(seed)
        self.layers = [Linear(n_in, n_hidden, rng), ReLU(), Linear(n_hidden, n_out, rng)]

    def __call__(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        for layer in self.layers:
            x = layer(x)
        return x          # raw scores (logits), softmax happens inside the loss

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def predict(self, x):
        return np.argmax(self(x).data, axis=1)