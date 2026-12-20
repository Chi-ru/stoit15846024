# -*- coding: utf-8 -*-
"""
Created on Mon Apr 12 10:04:38 2021

@author: htchen
"""

from IPython import get_ipython
get_ipython().run_line_magic('reset', '-sf')

import math
import numpy as np
import numpy.linalg as la
import cv2
import matplotlib.pyplot as plt
import pandas as pd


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


# class 1
mean1 = np.array([0, 5])
sigma1 = np.array([[0.3, 0.2],[0.2, 1]])
N1 = 200
X1 = np.random.multivariate_normal(mean1, sigma1, N1)

# class 2
mean2 = np.array([3, 4])
sigma2 = np.array([[0.3, 0.2],[0.2, 1]])
N2 = 100
X2 = np.random.multivariate_normal(mean2, sigma2, N2)

# m1: mean of class 1
# m2: mean of class 2
m1 = np.mean(X1, axis = 0, keepdims=1)
m2 = np.mean(X2, axis = 0, keepdims=1)

# write you code here
# within-class scatter matrix: S_W = S_1 + S_2
D1 = X1 - m1
D2 = X2 - m2
S_W = D1.T @ D1 + D2.T @ D2
# between-class scatter matrix: S_B = (m2 - m1)^T (m2 - m1)   (2x2)
dm = m2 - m1
S_B = dm.T @ dm

# Fisher criterion J(w) = (w^T S_B w) / (w^T S_W w)
# 極大值發生在 S_W^-1 S_B w = lambda w, 取最大特徵值對應的特徵向量
lambdas, V = myeig(la.inv(S_W) @ S_B)
w = np.real(V[:, 0:1])          # 2x1
w = w / la.norm(w)
# S_B w 的方向恆為 (m2 - m1), 所以 w 也平行於 S_W^-1 (m2 - m1)
w_closed = la.inv(S_W) @ dm.T
w_closed = w_closed / la.norm(w_closed)
print(f'w (eigenvector)          = {w.ravel()}')
print(f'w (S_W^-1 (m2 - m1))     = {w_closed.ravel()}')

# 資料點在 w 上的投影: y = x^T w (純量), 投影點座標 = y * w^T
y1 = X1 @ w                      # N1x1
y2 = X2 @ w                      # N2x1
P1 = y1 @ w.T                    # N1x2
P2 = y2 @ w.T                    # N2x2

# 投影後的分離程度
print(f'class 1 projection: mean = {y1.mean():.3f}, std = {y1.std():.3f}')
print(f'class 2 projection: mean = {y2.mean():.3f}, std = {y2.std():.3f}')
print(f'Fisher criterion J(w) = {(w.T @ S_B @ w).item() / (w.T @ S_W @ w).item():.4f}')

plt.figure(dpi=288)

plt.plot(X1[:, 0], X1[:,1], 'r.')
plt.plot(X2[:, 0], X2[:,1], 'g.')

# write you code here
plt.plot(P1[:, 0], P1[:, 1], 'r.')
plt.plot(P2[:, 0], P2[:, 1], 'g.')

plt.axis('equal')  
plt.show()

