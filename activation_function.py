import numpy as np

def Relu(x):
    return np.max(0,x)

def Sigmoid(x):
    return 1/(1+np.exp(-x))

def Swish(x, beta=1.0):
    return x*(1+np.exp(-x))

def Swiglu(x, w1, w2, b1, b2, beta=1.0):
    hidden1 = np.dot(x,w1) + b1
    hidden2 = np.dot(x,w2) + b2
    return Swish(hidden1, beta) * hidden2

# softmax is also an activation func
# 这里实现 safe softmax, 也就是 减去最大值的softmax, 然后注意, softmax 函数是对一组分数 转成概率分布
def softmax(x):
    # 注意 numpy 的 是axis, 不是 dim; PyTorch 是 keepdim，NumPy 是 keepdims
    x_max = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x-x_max)
    
    return exp_x/np.sum(exp_x, axis=-1, keepdims=True)


