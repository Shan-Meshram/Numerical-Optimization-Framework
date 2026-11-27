import numpy as np

def func_hessian_eval(x, flag):
    hessf = np.zeros((len(x), len(x)))
    if flag == 2:
        hessf[0, 0] = 0.5
        hessf[1, 1] = 2/9
    elif flag == 4:
        hessf[0, 0] = -40*(x[1] - x[0]**2) + 80*x[0]**2 + 2
        hessf[0, 1] = -40*x[0]
        hessf[1, 0] = hessf[0, 1]
        hessf[1, 1] = 20
    else:
        raise ValueError('Wrong value of flag')
    return hessf