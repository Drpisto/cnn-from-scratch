from cnn import pol , pol_backward ,convolve2d , relu , relu_derivative ,sigmoid_derivative ,sigmoid
import numpy as np







class full_connceted:
    def __init__(self,input,output):
        self.wight = np.random.rand(input,output)
        self.bais = np.random.rand(1,output)
        
        pass
    def forward(self,x):
        Z =  (x @ self.wight)  + self.bais
        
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
        
        
        dl_dx = delta @ self.wight.T 

        return dl_dw, dl_db, dl_dx
    





class convirtion:
    def __init__(self,kernal_size, kernal_number):
        self.kernal_number = kernal_number
        self.kernal = np.random.rand(kernal_number,kernal_size,kernal_size)
        self.bais = np.random.rand(kernal_number)
        self.last_input = None
        self.last_conv = []
        self.last_relu = []
        self.last_pool = []
    def forward(self,pictur):
        self.last_input = pictur
        self.last_conv = []
        self.last_relu = []
        self.last_pool = []
        for i in range(self.kernal_number):
            conv = convolve2d(pictur, self.kernal[i], mode="valid") + self.bais[i]
            relu_out = relu(conv)
            pool_out = pol(relu_out)
            self.last_conv.append(conv)
            self.last_relu.append(relu_out)
            self.last_pool.append(pool_out)
        
        return np.stack(self.last_pool)

    def backward(self, d_out):
        d_kernal = np.zeros_like(self.kernal)
        d_bais = np.zeros_like(self.bais)
        d_input = np.zeros_like(self.last_input)

        for i in range(self.kernal_number):
            d_pool = d_out[i]
            d_relu = pol_backward(d_pool, self.last_relu[i])
            d_conv = d_relu * relu_derivative(self.last_conv[i])
            

            d_bais[i] = np.sum(d_conv)
            d_kernal[i] = convolve2d(self.last_input, d_conv, mode="valid")
            d_input += convolve2d(d_conv, self.kernal[i], mode="full")

        return d_kernal, d_bais, d_input
    
    def graudn(self, d_k, d_b, learnning_rate=0.01):
        self.kernal -= learnning_rate * d_k
        self.bais -= learnning_rate * d_b
        




x = np.random.randn(28, 28)
y = np.random.rand(1,1)


layer1 = full_connceted(16000,1000)
layer2 = full_connceted(1000,2)



c_layer1 = convirtion(kernal_size=3, kernal_number=32)
c_layer2 = [convirtion(kernal_size=3, kernal_number=20) for _ in range(32)]

out = c_layer1.forward(x)
out2 = np.array([c_layer2[i].forward(out[i]) for i in range(out.shape[0])])

x_fc = out2.flatten()[None, :]

Z1, A1 = layer1.forward(x_fc)
Z2, A2 = layer2.forward(A1)

dl_dw2, dl_db2, dA1 = layer2.backward(A1, Z2, A2, y)
dl_dw1, dl_db1, dl_dx = layer1.backward(x_fc, Z1, A1, dA1, last="z")








dl_dx = dl_dx.reshape(out2.shape)

print(dl_dx.shape)
lr = 0.01
d_k_list = []
d_b_list = []
d_x_list = []
for i in range(out.shape[0]):
    d_k_i, d_b_i, d_x_i = c_layer2[i].backward(dl_dx[i])
    d_k_list.append(d_k_i)
    d_b_list.append(d_b_i)
    d_x_list.append(d_x_i)
    c_layer2[i].graudn(learnning_rate=lr, d_k=d_k_i, d_b=d_b_i)

d_k = np.stack(d_k_list)
d_b = np.stack(d_b_list)
d_x = np.stack(d_x_list)

d_k1, d_b1, d_x1 = c_layer1.backward(d_x)
c_layer1.graudn(learnning_rate=0.01, d_k=d_k1, d_b=d_b1)

print("out shape:", out.shape)
print("d_k shape:", d_k.shape)
print("d_b shape:", d_b.shape)
print("d_x shape:", d_x.shape)


print("out2 shape:", out2.shape)
print("d_k1 shape:", d_k1.shape)
print("d_b1 shape:", d_b1.shape)
print("d_x1 shape:", d_x1.shape)
"""
Z , A = layer2.forward(x_fc)

Z2 , A2 = layer1.forward(A)



dl_dw , dl_db , delta = layer2.backward(x_fc ,Z,A,y)
dl_dw1 , dl_db1 , dl_dx = layer1.backward(A ,Z2 , A2 , delta)

"""
