from model import max_pool , max_pool_backward , convolve2d , relu , relu_derivative , sigmoid_derivative , sigmoid
import numpy as np




class FullyConnected:
    def __init__(self, input, output):
        self.weight = np.random.rand(input, output)
        self.bias   = np.random.rand(1, output)

        pass
    def forward(self, x):
        Z =  (x @ self.weight)  + self.bias

        A = relu(Z)
        return Z , A

    def backward(self, x, Z, A, error_or_delta, last=None):

        if last is None:
            dl_da = 2 * (A - error_or_delta)
            delta = dl_da * relu_derivative(Z)
        else:
            delta = error_or_delta * relu_derivative(Z)

        dl_dw = x.T @ delta
        dl_db = np.sum(delta, axis=0, keepdims=True)

        dl_dx = delta @ self.weight.T

        return dl_dw, dl_db, dl_dx




class ConvLayer:
    def __init__(self, kernel_size, kernel_number):
        self.kernel_number = kernel_number
        self.kernel = np.random.rand(kernel_number, kernel_size, kernel_size)
        self.bias   = np.random.rand(kernel_number)
        self.last_input = None
        self.last_conv  = []
        self.last_relu  = []
        self.last_pool  = []

    def forward(self, image):
        self.last_input = image
        self.last_conv  = []
        self.last_relu  = []
        self.last_pool  = []
        for i in range(self.kernel_number):
            conv     = convolve2d(image, self.kernel[i], mode="valid") + self.bias[i]
            relu_out = relu(conv)
            pool_out = max_pool(relu_out)
            self.last_conv.append(conv)
            self.last_relu.append(relu_out)
            self.last_pool.append(pool_out)

        return np.stack(self.last_pool)

    def backward(self, d_out):
        d_kernel = np.zeros_like(self.kernel)
        d_bias   = np.zeros_like(self.bias)
        d_input  = np.zeros_like(self.last_input)

        for i in range(self.kernel_number):
            d_pool = d_out[i]
            d_relu = max_pool_backward(d_pool, self.last_relu[i])
            d_conv = d_relu * relu_derivative(self.last_conv[i])

            d_bias[i]   = np.sum(d_conv)
            d_kernel[i] = convolve2d(self.last_input, d_conv, mode="valid")
            d_input    += convolve2d(d_conv, self.kernel[i], mode="full")

        return d_kernel, d_bias, d_input

    def update_weights(self, d_k, d_b, learning_rate=0.01):
        self.kernel -= learning_rate * d_k
        self.bias   -= learning_rate * d_b





