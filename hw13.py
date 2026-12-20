# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 04:49:08 2026

@author: htchen
"""

# If this script is not run under spyder IDE, comment the following two lines.
from IPython import get_ipython
get_ipython().run_line_magic('reset', '-sf')

import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold


hw8_csv = pd.read_csv('data/hw13.csv')
hw8_dataset = hw8_csv.to_numpy(dtype = np.float64)

X0 = hw8_dataset[:, 0:2]
y = hw8_dataset[:, 2]

fig = plt.figure(dpi=288)
plt.plot(X0[y == 1, 0], X0[y == 1, 1], 'r.', label=r'$\omega_1$')
plt.plot(X0[y == -1, 0], X0[y == -1, 1], 'b.', label=r'$\omega_2$')
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.axis('equal')
plt.legend()
plt.show()

# write your code here
# 分類方法: SVM with Gaussian (RBF) kernel
#   kappa(x, x') = exp(-gamma * ||x - x'||^2)
#   決策函數 f(x) = sum_i alpha_i y_i kappa(x_i, x) + b,  f(x) = 0 為分類邊界
# 用 5-fold cross validation 選擇參數 C 與 gamma
param_grid = {'C': [0.1, 1, 10, 100],
              'gamma': [0.001, 0.01, 0.05, 0.1, 0.5]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
search = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=cv)
search.fit(X0, y)
clf = search.best_estimator_

print(f'best parameters: {search.best_params_}')
print(f'5-fold cross validation accuracy: {search.best_score_:.4f}')
print(f'training accuracy: {clf.score(X0, y):.4f}')
print(f'number of support vectors: {len(clf.support_)}')

# 畫出分類邊界線及著色
x1_grid, x2_grid = np.meshgrid(np.linspace(-10, 10, 400), np.linspace(-10, 10, 400))
grid = np.column_stack((x1_grid.ravel(), x2_grid.ravel()))
f = clf.decision_function(grid).reshape(x1_grid.shape)

fig = plt.figure(dpi=288)
# f > 0: 預測為 omega_1 (淺綠), f < 0: 預測為 omega_2 (深綠)
plt.contourf(x1_grid, x2_grid, f, levels=[f.min(), 0, f.max()],
             colors=['#238b45', '#c7e9c0'])
plt.contour(x1_grid, x2_grid, f, levels=[0], colors='k',
            linestyles='-.', linewidths=1.5)
plt.plot(X0[y == 1, 0], X0[y == 1, 1], 'r.', label=r'$\omega_1$')
plt.plot(X0[y == -1, 0], X0[y == -1, 1], 'b.', label=r'$\omega_2$')
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.axis('equal')
plt.legend(loc='upper right')
plt.show()


