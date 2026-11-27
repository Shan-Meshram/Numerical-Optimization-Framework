import numpy as np

def stepsize_stopcond(ftry, cfac, fk, gradfk, pk, alpj, flag):
    stopcond = 0
    if flag == 1:
        # sufficient decrease (Armijo): f(xk + alp*pk) <= f(xk) + c*alp*grad'*pk
        frhs = fk + cfac*alpj*np.dot(gradfk, pk)
        if ftry <= frhs:
            stopcond = 1
    else:
        raise ValueError('only stop_flag = 1 implemented')
    return stopcond