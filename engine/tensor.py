import numpy as np

#A Tensor holds numbers, remembers how it was made, so that
# backward() can walk back through history and fill in .grad

def unbroadcast(grad, shape):
    # numpy stretches small arrays to fit big ones
    # on the way back, a stretched value was reused many times so its gradient is the summ
    # of all the places it was used -> shrink the gradient back to the original shape
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, _children=(), _operationName=""):
        self.data = np.array(data, dtype=np.float64)   # the numbers
        self.grad = np.zeros_like(self.data)           # d(loss) / d(this) starts at 0
        self._prev = set(_children) # the tensors that made me
        self._op = _operationName                      # the operation that made me
        self._backward = lambda: None # my own backward rule

    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    # operations witch each having fwd and bwd rules

    def add(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            # local derivative of a+b is 1 for both so just pass the gradient through
            self.grad += unbroadcast(out.grad, self.data.shape)
            other.grad += unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def mul(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            # local derivative of a*b: wrt a it is b. wrt b it is a
            self.grad += unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += unbroadcast(self.data * out.grad, other.data.shape)
        out._backward = _backward
        return out

    def matmul(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), "relu")

        def _backward():
            # gradient passes only where the input was positive
            self.grad += out.grad * (self.data > 0)
        out._backward = _backward
        return out

    def sum(self):
        out = Tensor(self.data.sum(), (self,), "sum")

        def _backward():
            self.grad += np.ones_like(self.data) * out.grad
        out._backward = _backward
        return out

    # back propagation

    def backward(self):
        #put all tensors in order, so a tensor comes after everything that made it
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for parent in v._prev:
                    build(parent)
                topo.append(v)
        build(self)

        # d(loss)/d(loss) = 1, then go from the loss back to the inputs
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    # so we can write a @ b + c 
    def __add__(self, o): return self.add(o)
    def __radd__(self, o): return self.add(o)
    def __mul__(self, o): return self.mul(o)
    def __rmul__(self, o): return self.mul(o)
    def __matmul__(self, o): return self.matmul(o)
    def __neg__(self): return self.mul(-1.0)
    def __sub__(self, o): return self.add(-(o if isinstance(o, Tensor) else Tensor(o)))

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op='{self._op}')"