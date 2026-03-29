from Net import Net
from functiones import FullyConnected , ConvLayer

net1 = Net([
    ConvLayer(kernel_size=3, kernel_number=32),
    [ConvLayer(kernel_size=3, kernel_number=20) for _ in range(32)],
    "flatten",
    FullyConnected(16000, 1000),
    FullyConnected(1000, 2),
])




out = net1.forward(x)       # forward pass
net1.backward(y, learnning_rate=0.01)   # backward + update