import numpy as np



def softmax(x):
    x_max = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x-x_max)
    return exp_x/np.sum(exp_x, axis=-1, keepdims=True)

# cross_entropy loss
def cross_entropy(y_pred, y_true):
    y_pred_soft = softmax(y_pred)
    loss = -np.sum((y_true * np.log(y_pred_soft)))/y_pred.shape[0]
    return loss


# kl 散度
def kl_loss(y_pred, y_true):
    y_pred_soft = softmax(y_pred)
    return np.sum(y_pred * (np.log(y_true) - np.log(y_pred)))