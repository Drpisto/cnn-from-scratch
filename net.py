from functiones import FullyConnected , ConvLayer
import numpy as np




class Net:
    def __init__(self , layers):
        self.layers = layers


    def forward(self , x):
        self.cache = []

        for layer in self.layers:

            if isinstance(layer , ConvLayer):
                out = layer.forward(x)
                self.cache.append(( "conv" , x , out ))
                x = out

            elif isinstance(layer , list):
                
                out2 = np.array([ layer[i].forward(x[i]) for i in range(x.shape[0]) ])
                self.cache.append(( "conv_list" , x , out2 ))
                x = out2

            elif layer == "flatten":
                original_shape = x.shape
                x = x.flatten()[None, :]
                self.cache.append(( "flatten" , original_shape , x ))

            elif isinstance(layer , FullyConnected):
                Z , A = layer.forward(x)
                self.cache.append(( "fc" , x , Z , A ))
                x = A

        return x


    def backward(self , y , learnning_rate=0.01):

        reversed_layers = list(reversed(self.layers))
        reversed_cache  = list(reversed(self.cache))

        delta = None

        for i , layer in enumerate(reversed_layers):
            info = reversed_cache[i]

            if isinstance(layer , FullyConnected):
                _ , x_in , Z , A = info

                if delta is None:
                    
                    dl_dw , dl_db , delta = layer.backward(x_in , Z , A , y)
                else:
                    dl_dw , dl_db , delta = layer.backward(x_in , Z , A , delta , last="z")

                layer.weight -= learnning_rate * dl_dw
                layer.bias   -= learnning_rate * dl_db

            elif layer == "flatten":
                original_shape = info[1]
                delta = delta.reshape(original_shape)

            elif isinstance(layer , list):
                _ , x_in , out2 = info
                d_out2 = delta

                d_x_list = []
                for j in range(len(layer)):
                    d_k_j , d_b_j , d_x_j = layer[j].backward(d_out2[j])
                    layer[j].update_weights(d_k=d_k_j , d_b=d_b_j , learning_rate=learnning_rate)
                    d_x_list.append(d_x_j)

                delta = np.stack(d_x_list)

            elif isinstance(layer , ConvLayer):
                _ , x_in , out = info
                d_k , d_b , delta = layer.backward(delta)
                layer.update_weights(d_k=d_k , d_b=d_b , learning_rate=learnning_rate)
