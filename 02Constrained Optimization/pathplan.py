import numpy as np
from scipy.optimize import linprog
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from my_optimizer import augmented_lagrangian

def setup_grid(N, x_start=0.0, x_end=4.0, obs_left=1.5, obs_right=2.5):
    """Create the x-grid and find the grid points that lie under the obstacle.

    Returns the grid x, the number of unknowns n = N + 1, and the indices
    of the grid points where the path must stay at or above the obstacle top.
    """
    x = np.linspace(x_start, x_end, N + 1)
    n = N + 1
    # Small tolerance so floating-point error does not drop boundary points
    tol = 1e-9
    obs = np.where((x >= obs_left - tol) & (x <= obs_right + tol))[0]
    return x, n, obs


def build_constraints(n, obs, obs_height=1.0):
    """Build the constraint matrices shared by the LP and the QP.

    Inequality (obstacle): y_i >= obs_height for i in obs, written in the
    solver's standard "<=" form as -y_i <= -obs_height.
    Equality (endpoints): y_0 = 0 and y_N = 0.
    """
    # One row per obstacle point, with -1 in that point's column
    A_ineq = np.zeros((len(obs), n))
    for row, i in enumerate(obs):
        A_ineq[row, i] = -1.0
    b_ineq = -obs_height * np.ones(len(obs))

    # Two rows: one pins the first point, the other pins the last point
    A_eq = np.zeros((2, n))
    A_eq[0, 0] = 1.0
    A_eq[1, n - 1] = 1.0
    b_eq = np.zeros(2)

    return A_ineq, b_ineq, A_eq, b_eq

def solve_lp(n, A_ineq, b_ineq, A_eq, b_eq):
    """Solve the minimum total movement problem as a linear program.

    The absolute values are handled by adding helper variables s, one per
    step. The unknown vector is z = [y, s], where s[i] >= |y[i+1] - y[i]|.
    Minimizing the sum of s then minimizes the total movement.
    """
    N = n - 1

    # First difference matrix: row i computes y[i+1] - y[i]
    D = np.diff(np.eye(n), axis=0)

    # Cost is zero for y and one for every s
    cost = np.concatenate([np.zeros(n), np.ones(N)])

    # D*y - s <= 0 and -D*y - s <= 0 together force s >= |D*y|
    I = np.eye(N)
    A_abs = np.vstack([np.hstack([D, -I]),
                       np.hstack([-D, -I])])
    b_abs = np.zeros(2 * N)

    # Obstacle rows only involve y, so s gets columns of zeros
    A_obs = np.hstack([A_ineq, np.zeros((A_ineq.shape[0], N))])

    A_lp = np.vstack([A_abs, A_obs])
    b_lp = np.concatenate([b_abs, b_ineq])

    # Same for the endpoint equalities
    A_eq_lp = np.hstack([A_eq, np.zeros((A_eq.shape[0], N))])

    # y can be any number, but s is a size so it cannot be negative
    bounds = [(None, None)] * n + [(0, None)] * N

    result = linprog(cost, A_ub=A_lp, b_ub=b_lp, A_eq=A_eq_lp, b_eq=b_eq,
                     bounds=bounds, method="highs")

    y = result.x[:n]
    return y, result.fun

def solve_qp_library(n, A_ineq, b_ineq, A_eq, b_eq):
    """Solve the smooth path problem with SciPy's built-in solver.

    Minimizes 0.5 * y' H y with H = D' D, which equals half the sum of
    squared steps. This is the reference answer we will later compare
    against our own optimizer.
    """
    D = np.diff(np.eye(n), axis=0)
    H = D.T @ D

    def objective(y):
        return 0.5 * y @ H @ y

    def gradient(y):
        return H @ y

    # SciPy wants inequalities in the form g(y) >= 0, so we rewrite
    # A_ineq @ y <= b_ineq as b_ineq - A_ineq @ y >= 0
    constraints = [
        {"type": "ineq", "fun": lambda y: b_ineq - A_ineq @ y},
        {"type": "eq", "fun": lambda y: A_eq @ y - b_eq},
    ]

    # Start from a flat path at zero
    y0 = np.zeros(n)
    result = minimize(objective, y0, jac=gradient,
                      constraints=constraints, method="SLSQP")

    return result.x, result.fun

def solve_qp_own(n, A_ineq, b_ineq, A_eq, b_eq):
    """Solve the smooth path problem with our own Augmented Lagrangian code.

    Uses the same objective 0.5 * y' H y with H = D' D as the library
    version, so the two answers can be compared directly.
    """
    D = np.diff(np.eye(n), axis=0)
    H = D.T @ D
    return augmented_lagrangian(H, A_ineq, b_ineq, A_eq, b_eq)  

def plot_paths(x, y_lp, y_lib, y_own, filename, obs_left=1.5, obs_right=2.5,
               obs_height=1.0):
    """Plot the LP path, the library QP path and our own QP path.

    The obstacle is drawn as a grey box. The two QP paths lie almost on top
    of each other, so the library path is drawn wide and ours is drawn thin
    on top, which keeps both visible.
    """
    N = len(x) - 1
    fig, ax = plt.subplots(figsize=(8, 4))

    # Draw the obstacle as a grey box
    ax.fill([obs_left, obs_right, obs_right, obs_left],
            [0, 0, obs_height, obs_height],
            color="lightgrey", label="Obstacle")

    ax.plot(x, y_lp, "ko--", linewidth=2, markersize=5, label="LP path")
    ax.plot(x, y_lib, "-", color="tab:orange", linewidth=6, alpha=0.6,
            label="QP path (SciPy SLSQP)")
    ax.plot(x, y_own, "bs-", linewidth=1.5, markersize=4,
            label="QP path (own Augmented Lagrangian)")

    # Mark the fixed start and end points
    ax.scatter([x[0], x[-1]], [0, 0], s=80, color="k", zorder=3)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Path optimization: LP vs QP (N = {N})")
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-0.2, 2.0)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8)

    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def run_case(N):
    """Run the LP and QP comparison for a given number of steps N.

    Solves the LP, the QP with the library solver and the QP with our
    own optimizer. Saves a plot and prints a one-line summary.
    """
    x, n, obs = setup_grid(N)
    A_ineq, b_ineq, A_eq, b_eq = build_constraints(n, obs)

    y_lp, obj_lp = solve_lp(n, A_ineq, b_ineq, A_eq, b_eq)
    y_lib, obj_lib = solve_qp_library(n, A_ineq, b_ineq, A_eq, b_eq)
    y_own, obj_own = solve_qp_own(n, A_ineq, b_ineq, A_eq, b_eq)

    plot_paths(x, y_lp, y_lib, y_own, f"pathplanning_N{N}.png")

    # Largest difference between the two QP paths at any grid point
    max_diff = np.max(np.abs(y_lib - y_own))

    # Exact answer: straight ramps up and down with a flat top over the obstacle
    y_exact = np.minimum(np.minimum(x / 1.5, (4.0 - x) / 1.5), 1.0)
    err_lib = np.max(np.abs(y_lib - y_exact))
    err_own = np.max(np.abs(y_own - y_exact))

    print(f"N = {N:3d} | LP = {obj_lp:.4f} | QP library = {obj_lib:.6f} | "
        f"QP own = {obj_own:.6f} | max |y_lib - y_own| = {max_diff:.2e} | "
        f"err lib = {err_lib:.2e} | err own = {err_own:.2e}")

    return x, y_lp, y_lib, y_own




if __name__ == "__main__":
    # N = 8 is the original case, the other three are larger values
    for N in [8, 16, 32, 64]:
        run_case(N)