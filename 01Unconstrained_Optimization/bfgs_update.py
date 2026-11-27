import numpy as np

def bfgs_update(Hk, sk, yk):
    # Hk : current approximation of the INVERSE Hessian
    # sk : change in x        (x_{k+1} - x_k)
    # yk : change in gradient (g_{k+1} - g_k)
    sty = np.dot(sk, yk)                  # curvature  s'y

    # the update is only valid (keeps Hk positive definite) if s'y > 0
    # otherwise skip the update and keep the old Hk
    if sty <= 1.0e-12:
        return Hk

    n = len(sk)
    I = np.eye(n)
    rho = 1.0 / sty
    # BFGS inverse-Hessian update:  H = (I - rho*s*y') H (I - rho*y*s') + rho*s*s'
    Hnew = (I - rho*np.outer(sk, yk)) @ Hk @ (I - rho*np.outer(yk, sk)) \
           + rho*np.outer(sk, sk)
    return Hnew
