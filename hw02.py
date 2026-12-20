# -*- coding: utf-8 -*-
"""
Created on Mon Mar 15 09:37:05 2021

@author: htchen
"""
# If this script is not run under spyder IDE, comment the following two lines.
from IPython import get_ipython
get_ipython().run_line_magic('reset', '-sf')

import math
import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import cv2

plt.rcParams['figure.dpi'] = 144 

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

# Read an image file(svd_demo1.jpg) and retain its brightness component.
img = cv2.imread('data/svd_demo1.jpg', cv2.IMREAD_GRAYSCALE)

# convert img to float data type
A = img.astype(dtype=np.float64)

# SVD of A
U, Sigma, V = mysvd(A)
VT = V.T


def compute_energy(X: np.ndarray):
    # return energy of X
    # For more details on the energy of a 2D signal,
    # see the assignment instructions
    # E(X) = sum of x_ij^2 = ||X||_F^2
    return np.sum(X * X)
    
    
# img_h and img_w are image's height and width, respectively
img_h, img_w = A.shape
# Compute SNR
keep_r = 201
rs = np.arange(1, keep_r)


# compute energy of A, and save it to variable Energy_A
energy_A = compute_energy(A)

# Decalre an array to save the energy of noise vs r.
# energy_N[r] is the energy of A - A_bar(sum of the first r components)
energy_N = np.zeros(keep_r) # energy_N[0]棄置不用

for r in rs:
    # A_bar is the sum of the first r comonents of SVD
    # A_bar is an approximation of A
    # Compute the energy of noise (A - A_bar) and store it to energy_N[r]
    A_bar = U[:, 0:r] @ Sigma[0:r, 0:r] @ VT[0:r, :]
    Noise = A - A_bar
    energy_N[r] = compute_energy(Noise)

# 計算snr和作圖
# write your code here
snr = 10.0 * np.log10(energy_A / energy_N[rs])

plt.figure()
plt.plot(rs, snr, 'r-')
plt.xlabel('r')
plt.ylabel('SNR')
plt.show()

# --------------------------
# verify that energy_N[r] equals the sum of lambda_i, i from r+1 to i=n,
# lambda_i is the eigenvalue of A^T @ A
# write your code here
# lambda_i = sigma_i^2 (由大到小排列)
lambdas = np.diag(Sigma) ** 2
print(f'||A||_F^2 = {energy_A:.6e},  sum(lambda_i) = {np.sum(lambdas):.6e}')
max_rel_err = 0.0
for r in rs:
    sum_lambda = np.sum(lambdas[r:])  # lambda_(r+1) + ... + lambda_n
    rel_err = abs(energy_N[r] - sum_lambda) / sum_lambda
    max_rel_err = max(max_rel_err, rel_err)
    if r in (1, 10, 50, 100, 200):
        print(f'r = {r:3d}: energy_N[r] = {energy_N[r]:.6e}, '
              f'sum(lambda_i, i=r+1..n) = {sum_lambda:.6e}')
print(f'max relative error for 1 <= r <= {keep_r - 1}: {max_rel_err:.3e}')
print('energy_N[r] == sum(lambda_i, i=r+1..n):',
      np.allclose(energy_N[rs], [np.sum(lambdas[r:]) for r in rs]))
