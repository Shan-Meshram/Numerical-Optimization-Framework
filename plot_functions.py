import numpy as np
import matplotlib.pyplot as plt
from func_eval_2d import func_eval_2d

# plotting range for each function: (x1 range, x2 range)
ranges = {2: ((-6, 6), (-6, 6)),
          4: ((-2, 2), (-1, 3))}

for flag in (2, 4):
    (a1, b1), (a2, b2) = ranges[flag]
    x1, x2 = np.meshgrid(np.linspace(a1, b1, 100), np.linspace(a2, b2, 100))
    f = func_eval_2d(x1, x2, flag)

    fig = plt.figure(figsize=(11, 4.5))

    ax = fig.add_subplot(1, 2, 1)                      # contour plot
    ax.contour(x1, x2, f, 25)
    ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_title('Contours')

    ax = fig.add_subplot(1, 2, 2, projection='3d')     # surface plot
    ax.plot_surface(x1, x2, f, cmap='viridis')
    ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('f')
    ax.set_title('Surface')

    fig.suptitle('Function (%s)' % ('a' if flag == 2 else 'b'))
    fig.savefig('func%d_plots.png' % flag, dpi=120)

plt.show()