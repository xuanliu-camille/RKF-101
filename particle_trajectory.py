"""
name: Xuan Liu
date: Jan 22 2026
description: RKF application on particle trajectory calculation
"""
import numpy as np
import matplotlib.pyplot as plt

"""
problem to be solved: 
d2r/dt2 + w(t)^2 * r = 0
w(t) = w0(1 + alpha * t)

problem solving: 
y = [r v] = [r dr/dt]
dy/dt = [dr/dt dv/dt] = [dr/dt -w^2 * r]

transferred to 1st order ODE: dv_dt + w^2 * r = 0
"""

# initial conditions
t0 = 0
tmax = 10
r0 = 1
# v = dr/dt
v0 = 0
# constants for RK method
w0 = 2 * np.pi
a = 0.5  # increase rate of frequency
N_RK = 1000
h_RK = (tmax - t0)/N_RK
# constants for RKF method
tol = 1e-6
hmax = h_RK
hmin = hmax/10

def f(t,y):
    r,v = y
    w = w0 * (1 + a * t)

    dv_dt = -(w ** 2) * r
    output = np.array([v,dv_dt])
    return output

# RK4 method
def runge_kutta_step(t,y,h):
    k1 = h * f(t,y)
    k2 = h * f(t + h/2,y + k1/2)
    k3 = h * f(t + h/2,y + k2/2)
    k4 = h * f(t + h,y + k3)

    ynew = y + (k1 + 2 * k2 + 2 * k3 + k4)/6
    return ynew

def runge_kutta_fehlberg(h0):
    t = t0
    y = y0
    h = h0
    solution = [y0]
    ts = [t]
    hs = [h]
    flag = 1
    while flag == 1:
        k1 = h * f(t,y)
        k2 = h * f(t + h/4,y + k1/4)
        k3 = h * f(t + (3/8) * h,y + (3/32) * k1 + (9/32) * k2)
        k4 = h * f(t + (12/13) * h, y + (1932/2197) * k1 - (7200/2197) * k2 + (7296/2197) * k3)
        k5 = h * f(t + h,y + (439/216) * k1 - 8 * k2 + (3680/513) * k3 - (845/4104) * k4)
        k6 = h * f(t + h/2,y - (8/27) * k1 + 2 * k2 - (3544/2565) * k3 + (1859/4104) * k4 - (11/40) * k5)
        R = (1/h) * np.linalg.norm((1/360) * k1 - (128/4275) * k3 - (2197/75240) * k4 + (1/50) * k5 + (2/55) * k6)
        if R <= tol:
            t = t + h
            y = y + (25/216) * k1 + (1408/2565) * k3 + (2197/4104) * k4 - (1/5) * k5
            solution.append(y)
            ts.append(t)
            hs.append(h)

        # update step size
        delta = 0.85 * (tol/R)**(1/4)
        if delta <= 0.1:
            h = 0.1 * h
        elif delta >= 4:
            h = 4 * h
        else:
            h = delta * h

        if h > hmax:
            h = hmax
        # jump out of the loop
        if t >= tmax:
            flag = 0
        elif t + h > tmax:
            h = tmax - t
        elif h < hmin:
            flag = 0
            print('minimum h exceeded')
            print('procedure completed unsuccessfully')

    return np.array(solution),np.array(ts),np.array(hs)

# time integration
def solve_system_RK(t0,t_end,y0,h):
    t = t0
    y = y0
    solution = [y0]
    while t < t_end:
        y = runge_kutta_step(t,y,h)
        solution.append(y)
        t = t + h
    return np.array(solution)

" RK application "
y0 = np.array([r0,v0])
solution_RK = solve_system_RK(t0 = t0,t_end=tmax,y0=y0,h=h_RK)

" RKF application "
h0 = (hmax + hmin)/2
solution_RKF,t_RKF,h_RKF = runge_kutta_fehlberg(h0)

# illustration
t_RK = np.linspace(t0,tmax+h_RK,N_RK+2)
plt.figure()
plt.scatter(t_RK,solution_RK[:,0],label='RK')
plt.scatter(t_RKF,solution_RKF[:,0],label='RKF')
plt.legend()
plt.xlabel('t')
plt.ylabel(' dr/dt ')
plt.title('v')

plt.figure()
plt.scatter(t_RK,solution_RK[:,1],label='RK')
plt.scatter(t_RKF,solution_RKF[:,1],label='RKF')
plt.legend()
plt.xlabel('t')
plt.ylabel(' dr2/d2t ')
plt.title('v')
plt.show()