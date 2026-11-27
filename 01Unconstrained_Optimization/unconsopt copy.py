import numpy as np
from func_eval import func_eval
from func_grad_eval import func_grad_eval
from get_direction import get_direction
from get_stepsize import get_stepsize
from bfgs_update import bfgs_update

def unconsopt(func_flag, dir_flag, x0, updt_flag=1, tolr=1.0e-8, maxiter=100, verbose=True):
    # func_flag : 2 -> function (a), 4 -> function (b)
    # dir_flag  : 1 steepest descent, 2 Newton, 3 BFGS
    # x0        : initial guess
    # updt_flag : step-size method, 1 backtracking, 2 quadratic interpolation
    stepsize_flags = [1, updt_flag, 1]   # init = 1, updt_flag, Armijo (sufficient decrease)

    # ---- initial point ----
    xk = np.array(x0, dtype=float)
    fk = func_eval(xk, func_flag)
    gradfk = func_grad_eval(xk, func_flag)

    # BFGS starts with the identity matrix as inverse-Hessian guess
    Hk = np.eye(len(xk))

    # ---- storage for plots later ----
    xvals = [xk.copy()]            # x at each iteration
    fvals = [fk]                   # f(x_k) at each iteration
    alps = []                      # step size alpha_k at each outer iteration
    nins = []                      # inner (line-search) trials, j+1, at each outer iteration
    opt_found = False

    for it in range(1, maxiter + 1):
        # stopping test: gradient (almost) zero means we are at a minimum
        if np.linalg.norm(gradfk) < tolr:
            opt_found = True
            break

        # 1. direction
        pk = get_direction(func_flag, xk, dir_flag, fk, gradfk, Hk)

        # 2. step size (backtracking line search)
        alpk, nin = get_stepsize(func_flag, xk, stepsize_flags, pk, fk, gradfk)

        # 3. update the estimate
        xkp1 = xk + alpk*pk
        fkp1 = func_eval(xkp1, func_flag)
        gradfkp1 = func_grad_eval(xkp1, func_flag)

        # 4. BFGS only: update the inverse-Hessian approximation
        if dir_flag == 3:
            sk = xkp1 - xk                 # change in x
            yk = gradfkp1 - gradfk         # change in gradient
            Hk = bfgs_update(Hk, sk, yk)

        # prepare for the next iteration
        xk, fk, gradfk = xkp1, fkp1, gradfkp1

        # store history
        xvals.append(xk.copy()); fvals.append(fk)
        alps.append(alpk); nins.append(nin)

        if verbose:
            print('Iter: %03d  x=(%9.3e,%9.3e)  f=%9.3e  alpha=%9.3e  trials=%d'
                  % (it, xk[0], xk[1], fk, alpk, nin))

    if verbose:
        if opt_found:
            print('---- Optimal solution FOUND in %d iterations: x=(%.6f, %.6f), f=%.3e ----'
                  % (len(alps), xk[0], xk[1], fk))
        else:
            print('---- Optimal solution NOT found in %d iterations ----' % maxiter)

    return dict(x=np.array(xvals), f=np.array(fvals), alpha=np.array(alps),
                nin=np.array(nins), found=opt_found)