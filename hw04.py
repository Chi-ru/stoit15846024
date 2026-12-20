# -*- coding: utf-8 -*-
"""
Created on Sat Oct 19 07:35:13 2024

@author: htchen
"""

# If this script is not run under spyder IDE, comment the following two lines.
from IPython import get_ipython
get_ipython().run_line_magic('reset', '-sf')

import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)

X = np.array(
    [[9.88, 2.46, 7.32, 0.58, 1.60, 6.33],
     [8.16, 6.84, 0.23, 4.12, 2.76, 7.80],
     [3.53, 1.67, 6.41, 3.03, 6.33, 4.63],
     [5.46, 7.95, 8.28, 7.32, 4.14, 4.44],
     [1.05, 7.34, 6.13, 4.94, 2.21, 1.76],
     [7.97, 9.15, 3.24, 9.44, 5.38, 9.54]])
# X = np.genfromtxt('data/hw04.csv', delimiter=',')
m, n = X.shape
r = 6  # latent factor size

print('===== Initializing random P and Q matrices =====')
# initializ P and Q matrices
P = np.random.uniform(0, 10, size=(m, r))  # A mxr factor matrix.
Q = np.random.uniform(0, 10, size=(r, n))  # A rxn factor matrix.

print(f'1. P => \n{P}')
print(f'2. Q => \n{Q}')
print(f'3. P @ Q => \n{P @ Q}')
print(f'4. X => \n{X}')
# epochs: maximum number of iterations
epochs = 120000
# alpha: the learning rate
alpha = 0.001
# tolerance: if rmse measure is less than loss tolerance,
# quit gradien descent algorithm.
# The rmse measure is defined below:
#         rmse = sqrt(|X - P @ Q|^2 / (m x n))
tolerance = 1e-3

rmses_gd = np.zeros(epochs)  # store rmse of each epoch to rmses_gd
E = X - P @ Q
rmses_gd[0] = np.sqrt(np.sum(E * E) / (m * n))

for epoch in range(1, epochs):
    # update the factor matrix P and Q
    # write your code here
    # J = 0.5 * ||X - PQ||^2
    # dJ/dp_k = -sum_j (x_kj - p_k^T q_j) q_j  =>  dJ/dP = -E @ Q^T
    # dJ/dq_k = -sum_i (x_ik - p_i^T q_k) p_i  =>  dJ/dQ = -P^T @ E
    E = X - P @ Q
    grad_P = -E @ Q.T
    grad_Q = -P.T @ E
    P = P - alpha * grad_P
    Q = Q - alpha * grad_Q

    E = X - P @ Q
    rmse = np.sqrt(np.sum(E * E) / (m * n))
    rmses_gd[epoch] = rmse
    # stop if rmse lose is less than tolerance
    if rmse < tolerance:
        rmses_gd = rmses_gd[0:epoch + 1]
        break

print('\n\n')
print('===== Results of the matrix decomposition =====')
print(f'1. P => \n{P}')
print(f'2. Q => \n{Q}')
print(f'3. P @ Q => \n{P @ Q}')
print(f'4. X => \n{X}')
plt.plot(np.log10(rmses_gd))
plt.show()

"""

Note: As the matrices P and Q are generated randomly, the initial 
values of P, Q and PQ will differ from those shown below. 
But after we do matrix factorization, X and PQ should be pretty close.

Expected output:
------------------

===== Initializing random P and Q matrices =====
1. P => 
[[0.94 1.76 0.6  4.27 6.38 3.98]
 [3.08 6.32 7.57 2.52 7.88 6.11]
 [7.78 7.2  9.5  5.64 4.48 9.61]
 [9.13 1.17 9.36 7.97 0.87 7.96]
 [0.73 9.33 1.34 0.26 2.6  2.84]
 [8.44 2.56 5.08 4.41 0.44 3.02]]
2. Q => 
[[2.59 0.13 6.67 9.37 5.17 2.11]
 [4.15 8.86 6.8  8.53 2.59 6.21]
 [7.55 2.3  5.46 5.98 5.01 5.96]
 [6.46 7.31 2.5  0.6  9.85 3.85]
 [4.35 2.06 7.64 1.65 6.14 8.68]
 [5.77 2.86 0.07 1.86 4.59 6.47]]
3. P @ Q => 
[[ 92.55  72.8   81.23  47.96 111.91 114.03]
 [177.11 125.91 171.72 153.94 171.39 208.45]
 [233.06 164.55 201.67 219.84 233.56 240.5 ]
 [200.34 115.87 147.08 172.6  217.49 172.12]
 [ 80.1  101.19  96.31 104.18  66.21 109.38]
 [118.65  77.23 116.06 140.33 135.72 104.39]]
4. X => 
[[9.88 2.46 7.32 0.58 1.6  6.33]
 [8.16 6.84 0.23 4.12 2.76 7.8 ]
 [3.53 1.67 6.41 3.03 6.33 4.63]
 [5.46 7.95 8.28 7.32 4.14 4.44]
 [1.05 7.34 6.13 4.94 2.21 1.76]
 [7.97 9.15 3.24 9.44 5.38 9.54]]


===== Results of the matrix decomposition =====
1. P => 
[[-1.06  1.08 -0.81 -1.96  1.49  2.64]
 [-1.5   1.07  1.3  -0.87 -0.12  0.87]
 [ 2.82 -2.54  0.88  1.57 -1.36  0.71]
 [ 5.09 -3.76  2.27  1.1  -4.83  4.52]
 [-1.54  3.29 -2.34 -1.11  1.54  0.05]
 [ 1.76 -1.64  3.22  0.63 -3.12  1.81]]
2. Q => 
[[1.4  1.45 8.2  7.26 2.95 3.96]
 [4.04 7.01 6.47 7.73 5.24 6.33]
 [5.65 3.46 4.69 5.86 4.48 7.4 ]
 [6.13 7.47 2.02 0.95 7.82 6.24]
 [6.29 1.75 6.86 3.52 5.53 7.19]
 [5.38 4.27 2.46 0.47 3.71 4.24]]
3. P @ Q => 
[[9.88 2.46 7.32 0.58 1.6  6.33]
 [8.16 6.84 0.23 4.12 2.76 7.8 ]
 [3.53 1.67 6.41 3.03 6.33 4.63]
 [5.46 7.95 8.28 7.32 4.14 4.44]
 [1.05 7.34 6.13 4.94 2.21 1.76]
 [7.97 9.15 3.24 9.44 5.38 9.54]]
4. X => 
[[9.88 2.46 7.32 0.58 1.6  6.33]
 [8.16 6.84 0.23 4.12 2.76 7.8 ]
 [3.53 1.67 6.41 3.03 6.33 4.63]
 [5.46 7.95 8.28 7.32 4.14 4.44]
 [1.05 7.34 6.13 4.94 2.21 1.76]
 [7.97 9.15 3.24 9.44 5.38 9.54]]

"""