import numpy as np
import matplotlib.pyplot as plt
from unconsopt import unconsopt

# ---------------- experiment settings ----------------
funcs   = {2: 'Function (a)', 4: 'Function (b)'}
methods = {2: 'Newton', 3: 'BFGS'}                       # dir_flag : name
x0_list = {2: [[5, 4], [-6, 3]],                         # two initial guesses per function
           4: [[-1.2, 1], [3, -2]]}
stepsize_methods = {1: 'backtracking', 2: 'quad. interpolation'}   # updt_flag : name

colors = ['tab:blue', 'tab:red']                         # colour     -> initial guess
styles = {1: '-', 2: '--'}                               # line style -> step-size method
markers = {1: 'o', 2: 's'}
table = []          # rows of the summary table

for func_flag, fname in funcs.items():
    for dir_flag, mname in methods.items():

        # f(x_k), alpha_k and inner iterations (j+1) vs outer iteration k
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        for i, x0 in enumerate(x0_list[func_flag]):
            for updt_flag, sname in stepsize_methods.items():
                r = unconsopt(func_flag, dir_flag, x0, updt_flag=updt_flag, verbose=False)
                lab = 'x0=(%g,%g), %s' % (x0[0], x0[1], sname)
                kf = np.arange(len(r['f']))              # k = 0,1,...,N
                ka = np.arange(1, len(r['alpha']) + 1)   # k = 1,...,N
                kw = dict(color=colors[i], ls=styles[updt_flag], marker=markers[updt_flag],
                          ms=4, label=lab)
                ax[0].semilogy(kf, np.maximum(r['f'], 1e-30), **kw)   # clip so f=0 can be drawn
                ax[1].semilogy(ka, r['alpha'], **kw)
                ax[2].plot(ka, r['nin'], **kw)
                
                # store one row for the summary table
                table.append((fname, mname, x0, sname, len(r['alpha']), r['nin'].max(), r['nin'].sum()))

        ax[0].set_ylabel('f(x_k)');                 ax[0].set_title('Function value')
        ax[1].set_ylabel('step size  alpha_k');     ax[1].set_title('Step size')
        ax[2].set_ylabel('inner iterations (j+1)'); ax[2].set_title('Line-search trials')
        for a in ax:
            a.set_xlabel('outer iteration k'); a.grid(alpha=0.3)
        ax[0].legend(fontsize=8)
        fig.suptitle('%s : %s' % (fname, mname))
        fig.tight_layout()
        fig.savefig('hist_%s_func%d.png' % (mname, func_flag), dpi=120)

# ---------------- summary table ----------------
print('%-13s %-7s %-12s %-20s %-6s %-9s %-9s' %
      ('Function', 'Method', 'x0', 'Step-size method', 'Iters', 'Max j+1', 'Total j+1'))
for row in table:
    print('%-13s %-7s %-12s %-20s %-6d %-9d %-9d' %
          (row[0], row[1], str(row[2]), row[3], row[4], row[5], row[6]))

plt.show()