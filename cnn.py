import numpy as np
from scipy.signal import convolve2d




def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    # Derivative of ReLU: 1 for x>0, 0 for x<=0
    return (x > 0).astype(x.dtype)

def pol(pictur, strid=2):
    h, w = pictur.shape
    out_h, out_w = h // strid, w // strid
    reshaped = pictur[:out_h*strid, :out_w*strid].reshape(out_h, strid, out_w, strid)
    return reshaped.max(axis=(1, 3))





def pol_backward(d_out, original_input, strid=2):
    """
    d_out: المشتقة القادمة من الطبقة التالية (حجمها نصف حجم المدخلات الأصلية)
    original_input: المصفوفة التي دخلت لعملية الـ Pooling في التمرير الأمامي
    """
    h_in, w_in = original_input.shape
    
    d_input = np.zeros_like(original_input) # مصفوفة فارغة بنفس حجم المدخلات
    
    out_h, out_w = d_out.shape
    
    for i in range(out_h):
        for j in range(out_w):
            # 1. تحديد النافذة (Window) التي تم استخراج الماكس منها
            h_start, h_end = i * strid, i * strid + strid
            w_start, w_end = j * strid, j * strid + strid
            
            window = original_input[h_start:h_end, w_start:w_end]
            
            # 2. إيجاد مكان القيمة العظمى داخل النافذة (Mask)
            mask = (window == np.max(window))
            
            # 3. تمرير المشتقة فقط لمكان القيمة العظمى
            # نستخدم += في حال تكررت القيمة العظمى (رغم ندرتها)
            
            d_input[h_start:h_end, w_start:w_end] += mask * d_out[i, j]
            
    return d_input



def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)