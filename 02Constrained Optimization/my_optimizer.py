import numpy as np


def constraint_values(y, A_ineq, b_ineq, A_eq, b_eq):
    """Evaluate the constraint functions c(y) in the lecture notation.

    Equality constraints should be zero: c_eq = A_eq y - b_eq.
    Inequality constraints should be non-negative: c_ineq = b_ineq - A_ineq y.
    """
    c_eq = A_eq @ y - b_eq
    c_ineq = b_ineq - A_ineq @ y
    return c_eq, c_ineq


def aug_lagrangian_grad_hess(y, H, A_ineq, b_ineq, A_eq, b_eq,
                             lam_eq, lam_ineq, mu):
    """Gradient and Hessian of the augmented Lagrangian L_A at the point y.

    H is the matrix of the objective f(y) = 0.5 * y' H y.
    lam_eq and lam_ineq are the multipliers, and mu is the penalty weight.
    """
    c_eq, c_ineq = constraint_values(y, A_ineq, b_ineq, A_eq, b_eq)

    # An inequality only adds a penalty when lam - mu * c is positive
    shifted = lam_ineq - mu * c_ineq
    active = shifted > 0

    # Slope: objective part + equality part + inequality part
    grad = (H @ y
            - A_eq.T @ (lam_eq - mu * c_eq)
            + A_ineq.T @ np.maximum(0.0, shifted))

    # Curvature: only the active inequality rows add to the Hessian
    A_act = A_ineq[active]
    hess = H + mu * (A_eq.T @ A_eq) + mu * (A_act.T @ A_act)

    return grad, hess

def aug_lagrangian_value(y, H, A_ineq, b_ineq, A_eq, b_eq,
                         lam_eq, lam_ineq, mu):
    """Value of the augmented Lagrangian L_A at the point y.

    The line search in the Newton solver needs this value to check
    that each step actually lowers L_A.
    """
    c_eq, c_ineq = constraint_values(y, A_ineq, b_ineq, A_eq, b_eq)
    shifted = np.maximum(0.0, lam_ineq - mu * c_ineq)

    value = (0.5 * y @ H @ y
             - lam_eq @ c_eq
             + 0.5 * mu * c_eq @ c_eq
             + (shifted @ shifted - lam_ineq @ lam_ineq) / (2.0 * mu))
    return value


def newton_solve(y, args, tol=1e-8, max_iter=50):
    """Minimize L_A for fixed multipliers and mu using Newton's method.

    args holds everything L_A depends on except y. A simple backtracking
    line search halves the step until L_A decreases.
    """
    for _ in range(max_iter):
        grad, hess = aug_lagrangian_grad_hess(y, *args)
        if np.linalg.norm(grad) < tol:
            break

        # Newton direction: solve hess * step = -grad
        step = np.linalg.solve(hess, -grad)

        # Halve the step length until L_A goes down
        t = 1.0
        f_old = aug_lagrangian_value(y, *args)
        while aug_lagrangian_value(y + t * step, *args) > f_old and t > 1e-10:
            t *= 0.5
        y = y + t * step
    return y


def augmented_lagrangian(H, A_ineq, b_ineq, A_eq, b_eq,
                         mu=10.0, alpha=1.0, tol=1e-8, max_outer=50):
    """Minimize 0.5 * y' H y subject to the given constraints.

    Outer loop of the Augmented Lagrangian method: solve the unconstrained
    problem, update the multipliers, increase mu, and repeat until the
    constraints are met within tol.
    """
    n = H.shape[0]
    y = np.zeros(n)
    lam_eq = np.zeros(A_eq.shape[0])
    lam_ineq = np.zeros(A_ineq.shape[0])

    for _ in range(max_outer):
        args = (H, A_ineq, b_ineq, A_eq, b_eq, lam_eq, lam_ineq, mu)
        y = newton_solve(y, args)

        # Multiplier updates from the lecture notes
        c_eq, c_ineq = constraint_values(y, A_ineq, b_ineq, A_eq, b_eq)
        lam_eq = lam_eq - mu * c_eq
        lam_ineq = np.maximum(0.0, lam_ineq - mu * c_ineq)

        # Stop when equalities hold and no inequality is violated
        violation = max(np.max(np.abs(c_eq)), np.max(np.maximum(0.0, -c_ineq)))
        if violation < tol:
            break

        mu = (1.0 + alpha) * mu

    return y, 0.5 * y @ H @ y

if __name__ == "__main__":
    n = 9
    D = np.diff(np.eye(n), axis=0)
    H = D.T @ D
    A_ineq = np.zeros((3, n))
    A_ineq[0, 3] = A_ineq[1, 4] = A_ineq[2, 5] = -1.0
    b_ineq = -np.ones(3)
    A_eq = np.zeros((2, n))
    A_eq[0, 0] = A_eq[1, n - 1] = 1.0
    b_eq = np.zeros(2)

    y, obj = augmented_lagrangian(H, A_ineq, b_ineq, A_eq, b_eq)
    print("objective =", obj)
    print("y =", np.round(y, 4))