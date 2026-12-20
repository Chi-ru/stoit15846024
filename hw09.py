# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 16:27:35 2026

@author: 
"""
from plotly.subplots import make_subplots
import plotly.io as pio
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy.linalg as la
import numpy as np


# Simulate section 3.1 Pattern Classification for Synthetic Data
# in the article https://arxiv.org/pdf/1207.3538


# parameterized 3d unit ball: w1^2 + w2^2 + w^2 = 1
# w1 = sin(u) * cos(v)
# w2 = sin(u) * sin(v)
# w3 = cos(u)
# where 0 <= u <= pi, 0 <= v <= 2pi
N = 25 * 50
u = np.linspace(0.0, np.pi, 25)
v = np.linspace(0.0, 2.0 * np.pi, 50)
w1 = np.outer(np.sin(u), np.cos(v))
w2 = np.outer(np.sin(u), np.sin(v))
w3 = np.outer(np.cos(u), np.ones_like(v))

# X1: points on a sphere of radius r=40 applied to
#     a gaussian noise with covariance=1
X1 = 40 * np.column_stack((w1.flatten(), w2.flatten(), w3.flatten()))
X1 = X1 + np.random.randn(N, 3)

# X2: points on a sphere of radius r=100 applied to
#     a gaussian noise with covariance=1
X2 = 100 * np.column_stack((w1.flatten(), w2.flatten(), w3.flatten()))
X2 = X2 + np.random.randn(N, 3)

X = np.concatenate((X1, X2), axis=0)
y = np.concatenate((np.zeros(N), np.ones(N)), axis=None)

# write your code here


def kernel_pca(K: np.ndarray, n_components: int = 2):
    """
    Kernel PCA (論文 Eq. 25-29)
    K: N x N kernel matrix, K[i, j] = kappa(x_i, x_j)
    回傳前 n_components 個 kernel principal components (N x n_components)
    """
    n = K.shape[0]
    # Gram matrix (centralized kernel matrix): K~ = K - 1_N K - K 1_N + 1_N K 1_N
    one_n = np.full((n, n), 1.0 / n)
    K_c = K - one_n @ K - K @ one_n + one_n @ K @ one_n
    # K~ a = lambda a, 特徵值由大到小
    lambdas, A = la.eigh(K_c)
    idx = np.argsort(lambdas)[::-1][:n_components]
    lambdas, A = lambdas[idx], A[:, idx]
    # 正規化 a_k 使特徵空間中的主軸為單位向量: lambda_k * a_k^T a_k = 1
    A = A / np.sqrt(lambdas)
    # y_k(x_i) = sum_j a_kj * K~(x_i, x_j)  =>  Y = K~ @ A
    return K_c @ A


def sq_dist(X: np.ndarray):
    # ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i^T x_j
    sq = np.sum(X * X, axis=1)
    return np.maximum(sq[:, None] + sq[None, :] - 2.0 * X @ X.T, 0.0)


def plot_2d(Y, title):
    plt.figure(dpi=288)
    plt.plot(Y[y == 0, 0], Y[y == 0, 1], 'r.', label=r'$\omega_1$')
    plt.plot(Y[y == 1, 0], Y[y == 1, 1], 'b.', label=r'$\omega_2$')
    plt.title(title)
    plt.legend(loc='upper right')
    plt.show()


# 1. standard PCA
Xc = X - X.mean(axis=0)
_, _, VT = la.svd(Xc, full_matrices=False)
Y_pca = Xc @ VT[0:2, :].T

# 2. polynomial kernel PCA: kappa(x, y) = (x^T y)^d, d = 5
d = 5
Y_poly = kernel_pca((X @ X.T) ** d)

# 3. Gaussian kernel PCA: kappa(x, y) = exp(-||x - y||^2 / (2 sigma^2)), sigma = 27.8
sigma = 27.8
Y_gauss = kernel_pca(np.exp(-sq_dist(X) / (2.0 * sigma ** 2)))

# 分類能力: 是否能用 1st (或 2nd) kernel principal component 的門檻值線性分開?
for name, Y in (('standard PCA', Y_pca), ('polynomial kernel PCA', Y_poly),
                ('Gaussian kernel PCA', Y_gauss)):
    best = 0.0
    for k in range(2):
        for thr in np.unique(Y[:, k]):
            acc = np.mean((Y[:, k] > thr) == (y == 1))
            best = max(best, acc, 1.0 - acc)
    print(f'{name:22s}: best single-axis threshold accuracy = {best:.4f}')

ax = plt.figure(figsize=plt.figaspect(1), dpi=288).add_subplot(projection='3d')
ax.scatter(X1[:, 0], X1[:, 1], X1[:, 2], s=5,
           marker='o', c="red", label=r"$\omega_1$")
ax.scatter(X2[:, 0], X2[:, 1], X2[:, 2], s=5,
           marker='o', c="blue", label=r"$\omega_2$")
plt.legend(loc="upper right")
plt.show()

plot_2d(Y_pca, 'standard PCA')
plot_2d(Y_poly, f'polynomial kernel PCA (d = {d})')
plot_2d(Y_gauss, rf'Gaussian kernel PCA ($\sigma$ = {sigma})')

# uncomment the following code to display original data on the browser

# pio.renderers.default = 'browser'
# fig = go.Figure(data=[go.Scatter3d(name='$\omega_1$',
#                                    x=X1[:, 0], y=X1[:, 1], z=X1[:, 2],
#                                    mode='markers',
#                                    marker=dict(size=[5, 5, 5],
#                                                sizemode='diameter',
#                                                color='red',  # 關鍵：將顏色綁定到 Z 軸數值（或任何數值陣列）
#                                                showscale=True,  # 顯示右側的顏色刻度條
#                                                )
#                                    ),
#                       go.Scatter3d(name='$\omega_2$',
#                                    x=X2[:, 0], y=X2[:, 1], z=X2[:, 2],
#                                    mode='markers',
#                                    marker=dict(size=[5, 5, 5],
#                                                sizemode='diameter',
#                                                color='blue',  # 關鍵：將顏色綁定到 Z 軸數值（或任何數值陣列）
#                                                showscale=True,  # 顯示右側的顏色刻度條
#                                                )
#                                    )
#                       ]
#                 )
# fig.update_layout(title='3D plot of two spheres', autosize=True, showlegend=True,
#                   scene=dict(aspectmode='data',
#                              xaxis_title='x',
#                              yaxis_title='y',
#                              zaxis_title='z'),
#                   margin=dict(l=65, r=50, b=65, t=90))
# fig.show()
