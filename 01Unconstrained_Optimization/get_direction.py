import numpy as np
from func_hessian_eval import func_hessian_eval

def get_direction(func_flag, x, dir_flag, f, gradf, Hk=None):
    # func_flag : which function (2 -> (a), 4 -> (b))
    # x, f, gradf : current point, function value, gradient
    # Hk : current inverse-Hessian approximation (used only by BFGS)

    if dir_flag == 1:
        # Steepest descent: go opposite to the gradient
        p = -gradf

    elif dir_flag == 2:
        # Newton's method: solve  Hessian * p = -gradient
        hessf = func_hessian_eval(x, func_flag)
        p = -np.linalg.solve(hessf, gradf)

    elif dir_flag == 3:
        # BFGS quasi-Newton: same idea as Newton, but the inverse Hessian
        # is approximated by Hk (no second derivatives needed)
        p = -Hk @ gradf

    else:
        raise ValueError('Wrong value of dir_flag')
    return p