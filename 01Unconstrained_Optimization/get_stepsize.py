import numpy as np
from func_eval import func_eval
from stepsize_stopcond import stepsize_stopcond

def get_stepsize(func_flag, xk, stepsize_flags, pk, fk, gradfk):
    # stepsize_flags = [init_flag, updt_flag, stop_flag]
    #   updt_flag = 1 : backtracking (alpha -> rhofac*alpha)
    #   updt_flag = 2 : quadratic interpolation
    # returns  alpha  and  jj = j+1 = number of trials used (inner iterations)
    init_flag, updt_flag, stop_flag = stepsize_flags

    # initial step size
    if init_flag == 1:
        alp0 = 1.0
    else:
        raise ValueError('only init_flag = 1 implemented')

    rhofac = 0.5       # shrink factor for backtracking
    cfac = 1.0e-4      # Armijo constant
    maxiter = 100      # max number of trials

    slope = np.dot(gradfk, pk)     # phi'(0) = grad' * p  (negative for a descent direction)

    alpj = alp0
    for jj in range(1, maxiter + 1):
        xtry = xk + alpj*pk
        ftry = func_eval(xtry, func_flag)

        # accepted if sufficient decrease (Armijo) holds
        if stepsize_stopcond(ftry, cfac, fk, gradfk, pk, alpj, stop_flag) == 1:
            break

        # otherwise choose a smaller step and try again
        if updt_flag == 1:
            # backtracking: just shrink by a fixed factor
            alpj = rhofac*alpj
        elif updt_flag == 2:
            # quadratic interpolation through phi(0)=fk, phi'(0)=slope, phi(alpj)=ftry
            # minimiser of that quadratic:
            denom = 2.0*(ftry - fk - slope*alpj)
            alpnew = -slope*alpj**2 / denom
            # safeguard: new alpha must lie between 0.1*alpj and 0.5*alpj
            alpj = min(max(alpnew, 0.1*alpj), 0.5*alpj)
        else:
            raise ValueError('Wrong value of updt_flag')

    return alpj, jj