# CNN From Scratch 🧠

> No PyTorch. No TensorFlow. Just NumPy and math.

A Convolutional Neural Network built completely from scratch.
Every forward pass, every backward pass, every gradient — written by hand.

---

## What's inside

| File | What it does |
|------|-------------|
| `model.py` | Core math — `relu`, `sigmoid`, `max_pool`, `max_pool_backward` |
| `functiones.py` | Layer classes — `ConvLayer`, `FullyConnected` |
| `net.py` | `Net` class — stacks layers together |
| `test.py` | Example usage |

---

## Architecture

```
Input (28×28)
    ↓
ConvLayer      — filters · ReLU · MaxPool
    ↓
ConvLayer list — filters · ReLU · MaxPool
    ↓
Flatten
    ↓
FullyConnected — ReLU
    ↓
FullyConnected — Output
```

---

## What is implemented manually

- `relu` and `relu_derivative`
- `sigmoid` and `sigmoid_derivative`
- `max_pool` forward
- `max_pool_backward` — gradient through the max mask
- `ConvLayer` — forward + backward + weight update
- `FullyConnected` — forward + backward + weight update
- Full backpropagation chain from output back to input

---

## Usage

```python
from net import Net
from functiones import FullyConnected, ConvLayer
import numpy as np

net1 = Net([
    ConvLayer(kernel_size=3, kernel_number=32),
    [ConvLayer(kernel_size=3, kernel_number=20) for _ in range(32)],
    "flatten",
    FullyConnected(16000, 1000),
    FullyConnected(1000, 2),
])

x = np.random.rand(28, 28)
y = np.array([[1, 0]])

out = net1.forward(x)
net1.backward(y)
```

---

## Run

```bash
pip install numpy scipy
python test.py
```

---

*Built with curiosity and a lot of math.*
