import numpy as np

def func_grad_eval(x, flag):
    gradf = np.zeros(len(x))
    if flag == 2:
        gradf[0] = 0.5*x[0]
        gradf[1] = (2/9)*x[1]
    elif flag == 4:
        gradf[0] = -40*x[0]*(x[1] - x[0]**2) - 2*(1 - x[0])
        # gradf[1] = -20*(x[1] - x[0]**2)
        gradf[1] = 20*(x[1] - x[0]**2)
    else:
        raise ValueError('Wrong value of flag')
    return gradf