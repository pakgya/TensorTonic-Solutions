import math

def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    """
    Returns a list of loss values.
    """
    res = []
    for i, y in enumerate(y_true):
        p = y_pred[i]
        p_comp = min(1-eps, max(eps, p))
        res.append(-(y*math.log(p_comp)+(1-y)*math.log(1-p_comp)))
    return res