# -*- coding: utf-8 -*-
"""
Created on Mon Oct 21 12:38:53 2024

@author: htchen
"""

import numpy as np
import numpy.linalg as la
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

pts = 100
x = np.linspace(-2, 2, pts)
y = np.zeros(x.shape)

# square wave
pts2 = pts // 2
y[0:pts2] = -1
y[pts2:] = 1

T0 = np.max(x) - np.min(x)
f0 = 1.0 / T0
omega0 = 2.0 * np.pi * f0

n = 5
"""
Fourier Series:
  y = a_0 + a_1 * cos(omega0 x) + a_2 * cos(omega0 x) + ...+ a_n * cos(omega0 nx)
          + b_1 * cos(omega0 x) + b_2 * cos(omega0 x) + ...+ b_n * cos(omega0 nx)

Compute the coefficients: a_k and b_k
  step1: w = [a_0 a_1 a_2 ... a_n b_1 b_2 ... b_n] is (2n+1)-vector
  step2: generate X=[1 cos(omega0 x) cos(omega0 2x) ... cos(omega0 nx) sin(omega0 x) sin(omega0 2x) ... sin(omega0 nx)]
  step3: SVD of X => X=USV^T
  step4: w = V @ S^-1 @ U^T @ y
"""
# write your code here
# step2: X = [1, cos(k omega0 x) (k=1..n), sin(k omega0 x) (k=1..n)]  (pts x (2n+1))
k = np.arange(1, n + 1)
kx = omega0 * np.outer(x, k)          # kx[i, j] = omega0 * (j+1) * x[i]
X = np.column_stack((np.ones(pts), np.cos(kx), np.sin(kx)))

# step3: SVD of X => X = U S V^T
U, S, V = mysvd(X)

# step4: w = V @ S^-1 @ U^T @ y
w = V @ la.inv(S) @ U.T @ y

print(f'a_0 = {w[0]:.4f}')
print(f'a_k (k=1..{n}) = {np.round(w[1:n + 1], 4)}')
print(f'b_k (k=1..{n}) = {np.round(w[n + 1:], 4)}')

y_bar = X @ w
plt.plot(x, y_bar, 'g-', label='predicted values') 
plt.plot(x, y, 'b-', label='true values')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()


