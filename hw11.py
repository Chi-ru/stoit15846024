# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 20:41:27 2026

@author: htchen
"""

import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import pandas as pd


# time
dt = 0.002
t = np.arange(0, 6.001, dt)
# true signal
r = 2
f0 = 1
T0 = 1 / f0
s = r * np.sin(2 * np.pi * f0 * t)
# measure noise
n = np.random.randn(len(t))
# noisy signal
y = s + n
# plot noisy signal and true signal
plt.scatter(t, y, s=2, marker='.', c='r', label='Noisy Signal: $y(t)$')
plt.scatter(t, s, s=2, marker='.', c='k', label='True Signal: $s(t)$')
plt.ylim(-7,7)
plt.xlabel('$t$')
plt.legend(loc='best')
plt.show()

# covariance of error of model: s(t) = s(t-dt) + dt*v(t-dt) + w1(t)
accel = -4 * np.pi * np.pi * f0 * f0 * r * np.sin(2 * np.pi * f0 * t)
cov_w1 = dt * dt * dt * dt * np.mean(accel * accel)

# covariance of error of model: v(t) = v(t-dt) + w2(t)
accel = -4 * np.pi * np.pi * f0 * f0 * r * np.sin(2 * np.pi * f0 * t)
cov_w2 = dt * dt * np.mean(accel * accel)
cov_w1_w2 = np.mean(accel * dt * accel* dt * dt)
# Q: the covariance of the process noise
Q = np.array([[cov_w1, cov_w1_w2],
              [cov_w1_w2, cov_w2]], dtype = np.float64)

# R: the covariance of the measurement noise
R = np.array([[np.mean(n * n)]])

# 
N = len(y) # number of sample points
x = np.array([[y[0]],[0]], dtype = np.float64) # state vector
F = np.array([
    [1, dt],
    [0, 1]])
H = np.array([[1, 0]])

P = np.eye(2, dtype = np.float64()) # a posteriori estimate covariance matrix
I = np.eye(2, dtype = np.float64())


# write your code gere
s_hat = np.zeros(N)          # 濾波後的位置估計
v_hat = np.zeros(N)          # 濾波後的速度估計
s_hat[0], v_hat[0] = x[0, 0], x[1, 0]

for k in range(1, N):
    # --- predict ---
    # a priori state estimate: x(t|t-dt) = F x(t-dt|t-dt)
    x = F @ x
    # a priori estimate covariance: P(t|t-dt) = F P F^T + Q
    P = F @ P @ F.T + Q

    # --- update ---
    # innovation (measurement residual) and its covariance
    innov = np.array([[y[k]]]) - H @ x
    S = H @ P @ H.T + R
    # Kalman gain
    K = P @ H.T @ la.inv(S)
    # a posteriori state estimate and covariance
    x = x + K @ innov
    P = (I - K @ H) @ P

    s_hat[k], v_hat[k] = x[0, 0], x[1, 0]

rmse_noisy = np.sqrt(np.mean((y - s) ** 2))
rmse_kf = np.sqrt(np.mean((s_hat - s) ** 2))
print(f'RMSE of noisy signal    y(t)  vs s(t): {rmse_noisy:.4f}')
print(f'RMSE of Kalman estimate s^(t) vs s(t): {rmse_kf:.4f}')

plt.scatter(t, s_hat, s=2, marker='.', c='r', label=r'Predicted Signal: $\hat{s}(t)$')
plt.scatter(t, s, s=2, marker='.', c='k', label='True Signal: $s(t)$')
plt.ylim(-7, 7)
plt.xlabel('$t$')
plt.legend(loc='best')
plt.show()


