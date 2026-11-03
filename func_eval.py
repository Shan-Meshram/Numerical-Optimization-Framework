def func_eval(x, flag):
    # x is a numpy array [x1, x2]
    if flag == 2:      # (a)
        return x[0]**2/4 + x[1]**2/9
    elif flag == 4:    # (b)
        return 10*(x[1] - x[0]**2)**2 + (1 - x[0])**2
    else:
        raise ValueError('Wrong value of flag')