# -*- coding: utf-8 -*-
"""
Created on Mon Mar 15 09:37:05 2021

@author: htchen
"""
# If this script is not run under spyder IDE, comment the following two lines.
import pandas as pd
import matplotlib.pyplot as plt
import numpy.linalg as la
import numpy as np
import math
from IPython import get_ipython
get_ipython().run_line_magic('reset', '-sf')


# calculate the eigenvalues and eigenvectors of a squared matrix
# the eigenvalues are decreasing ordered

def myeig(A, symmetric=False):
    if symmetric:
        lambdas, V = np.linalg.eigh(A)
    else:
        lambdas, V = np.linalg.eig(A)
    # lambdas, V may contain complex value
    lambdas_real = np.real(lambdas)
    sorted_idx = lambdas_real.argsort()[::-1]
    return lambdas[sorted_idx], V[:, sorted_idx]

# SVD: A = U * Sigma * V^T
# V: eigenvector matrix of A^T * A; U: eigenvector matrix of A * A^T


def mysvd(A):
    lambdas, V = myeig(A.T @ A, symmetric=True)
    lambdas, V = np.real(lambdas), np.real(V)
    # if A is full rank, no lambda value is less than 1e-6
    # append a small value to stop rank check
    lambdas = np.append(lambdas, 1e-12)
    rank = np.argwhere(lambdas < 1e-6).min()
    lambdas, V = lambdas[0:rank], V[:, 0:rank]
    U = A @ V / np.sqrt(lambdas)
    Sigma = np.diag(np.sqrt(lambdas))
    return U, Sigma, V


hw07_csv = pd.read_csv('data/hw07.csv')
hw07_dataset = hw07_csv.to_numpy(dtype=np.float64)

hours = hw07_dataset[:, 0]
sulfate = hw07_dataset[:, 1]


# least squares by SVD: w = V @ S^-1 @ U^T @ y
def lstsq_svd(X, y):
    U, S, V = mysvd(X)
    return V @ la.inv(S) @ U.T @ y


def rmse(e):
    return np.sqrt(np.mean(e * e))


# 預測曲線用較密的時間點來畫
t_dense = np.linspace(hours.min(), hours.max(), 500)

# ------------------------------------------------------------
# 1. 濃度 vs 時間: 多項式回歸 (直接在線性尺度上擬合)
#    sulfate = w0 + w1 * u + w2 * u^2 + ... + wd * u^d
#    u 是把時間線性縮放到 [-1, 1], 避免 X^T X 條件數過大
# ------------------------------------------------------------
deg1 = 5
t_mid = (hours.max() + hours.min()) / 2
t_half = (hours.max() - hours.min()) / 2
X1 = np.vander((hours - t_mid) / t_half, deg1 + 1, increasing=True)
w1 = lstsq_svd(X1, sulfate)
y1_dense = np.vander((t_dense - t_mid) / t_half, deg1 + 1, increasing=True) @ w1
rmse1 = rmse(X1 @ w1 - sulfate)

plt.figure()
plt.plot(hours, sulfate, 'r.', markersize=6)
plt.plot(t_dense, y1_dense, 'b-')
plt.title('concentration vs time')
plt.xlabel('time in hours')
plt.ylabel('sulfate concentration (times $10^{-4}$)')
plt.show()

print(f'[1] polynomial regression (degree {deg1}) in linear scale: RMSE = {rmse1:.4f}')
print("""    評估: 這個迴歸不好.
    (a) 濃度在前 10 小時急速下降, 之後緩慢遞減, 這種「先陡後平」的曲線
        不是低次多項式能描述的, 所以前幾個點的誤差特別大.
    (b) 預測曲線上下波動, 不是單調遞減, 不符合硫酸鹽被代謝後濃度只會
        越來越低的物理意義. 提高次數雖然能讓 RMSE 下降, 但波動會更嚴重
        (overfitting), 而且在資料範圍外的外插會發散.""")

# ------------------------------------------------------------
# 2. log(濃度) vs log(時間): 在 log-log 尺度做多項式回歸
#    log(sulfate) = w0 + w1 * log(t) + w2 * log(t)^2 + w3 * log(t)^3
#    若只取 1 次, 即 power law: sulfate = e^w0 * t^w1
# ------------------------------------------------------------
deg2 = 3
log_t = np.log(hours)
log_s = np.log(sulfate)
X2 = np.vander(log_t, deg2 + 1, increasing=True)
w2 = lstsq_svd(X2, log_s)
y2_dense = np.exp(np.vander(np.log(t_dense), deg2 + 1, increasing=True) @ w2)
rmse2_log = rmse(X2 @ w2 - log_s)
rmse2 = rmse(np.exp(X2 @ w2) - sulfate)

plt.figure()
plt.plot(hours, sulfate, 'r.', markersize=6)
plt.plot(t_dense, y2_dense, 'b-')
plt.xscale("log")
plt.yscale("log")
plt.title('concentration vs time (log-log scale)')
plt.xlabel('time in hours')
plt.ylabel('sulfate concentration  (times $10^{-4}$)')
plt.show()

print(f'\n[2] polynomial regression (degree {deg2}) in log-log scale:')
print(f'    w = {np.round(w2, 4)}')
print(f'    RMSE (log scale) = {rmse2_log:.4f}, RMSE (linear scale) = {rmse2:.4f}')
print("""    評估: 這個迴歸好.
    (a) 在 log-log 尺度下資料幾乎是一條略微彎曲的直線, 用 3 次多項式就能
        貼合所有點, 換回線性尺度的 RMSE 只有第 1 種方法的約 1/10.
    (b) 預測曲線單調遞減, 符合藥物動力學中濃度隨時間衰減 (近似 power law)
        的特性. 但第 3 項讓曲線在 t > 180 小時時加速下降, 外插仍要小心.""")
