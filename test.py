from net import Net
from functiones import FullyConnected , ConvLayer
import numpy as np
net1 = Net([
    ConvLayer(kernel_size=3, kernel_number=32),
    [ConvLayer(kernel_size=3, kernel_number=20) for _ in range(32)],
    "flatten",
    FullyConnected(16000, 1000),
    FullyConnected(1000, 2),
])



x = np.random.rand( 28, 28)  # example input
y = np.array([[1, 0]])          # example target
out = net1.forward(x) 
print(out)      # forward pass
net1.backward(y)   # backward + update