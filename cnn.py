import numpy as np
from scipy.signal import convolve2d




def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    # Derivative of ReLU: 1 for x>0, 0 for x<=0
    return (x > 0).astype(x.dtype)

def max_pool(image, stride=2):
    h, w = image.shape
    out_h, out_w = h // stride, w // stride
    reshaped = image[:out_h*stride, :out_w*stride].reshape(out_h, stride, out_w, stride)
    return reshaped.max(axis=(1, 3))




def max_pool_backward(d_out, original_input, stride=2):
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
            h_start, h_end = i * stride, i * stride + stride
            w_start, w_end = j * stride, j * stride + stride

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
