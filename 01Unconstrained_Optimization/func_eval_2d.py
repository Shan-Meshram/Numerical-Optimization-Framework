def func_eval_2d(x1, x2, flag):
    # same functions, but x1, x2 can be whole meshgrid arrays (used for plotting)
    if flag == 2:
        return x1**2/4 + x2**2/9
    elif flag == 4:
        return 10*(x2 - x1**2)**2 + (1 - x1)**2
    else:
        raise ValueError('Wrong value of flag')