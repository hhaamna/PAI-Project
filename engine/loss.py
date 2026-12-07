import numpy as np
from .tensor import Tensor

# ENGINE PART 3: softmax + cross-entropy, fused into one operation


def softmax(logits_data):
    shifted = logits_data - logits_data.max(axis=1, keepdims=True)   # log-sum-exp trick: avoids overflow
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    # logits: Tensor (B, classes)      y: integer labels, shape (B,)
    y = np.asarray(y, dtype=int)
    B = logits.data.shape[0]
    probs = softmax(logits.data)

    # loss = average of  -ln(probability given to the correct class)
    # computed as  logsumexp(scores) - (score of the correct class)  which is the same number, but stays
    # exact even when the correct class's probability is so tiny that it rounds to 0 (no log(0) problem)
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=1))
    loss_value = (log_sum_exp - shifted[np.arange(B), y]).mean()
    out = Tensor(loss_value, (logits,), "cross_entropy")

    def _backward():
        # the fused gradient is simply (probabilities - one_hot_answer) / batch_size
        grad = probs.copy()
        grad[np.arange(B), y] -= 1.0
        logits.grad += out.grad * grad / B
    out._backward = _backward
    return out
