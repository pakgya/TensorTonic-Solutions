import numpy as np
import math
def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    n = len(X)
    m = X[0].shape[0]
    w = np.zeros(m)
    b = 0.0
    for i in range(steps):
        p = _sigmoid(X@w + b)
        for f in range(n):
            if m > 2:
                for q in range(m):
                    l_each = y[f][q]*math.log(p[f][q])+(1-y[f][q])*math.log(1-p[f][q])
            else:
                l_each = y[f]*math.log(p[f])+(1-y[f])*math.log(1-p[f])
        l = -(1/n*l_each)
        grad = np.zeros(m)
        diff = 0
        for j in range(n):
            for k in range(m):
                grad[k] += (p[j]-y[j])*X[j][k]
            diff += (p[j]-y[j])
        grad /= n
        diff /= n
        b -= diff*lr
        for k in range(m):
            w[k] -= grad[k]*lr
    return (w, b) 