# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 05:41:23 2026

@author: htchen
"""

from IPython import get_ipython
get_ipython().run_line_magic('reset', '-sf')
import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import pandas as pd
figdpi = 400

hw10_csv = pd.read_csv('data/hw10.csv').to_numpy(dtype = np.float64)
t = hw10_csv[:, 0] # time
huxi_vec = hw10_csv[:, 1] # inspiratory flow rate flow rate

# integrating inspiratory flow over time yields volume
huxi_vol = np.cumsum(huxi_vec) * 0.01

# write your code here
# 感測器偏壓 b 是一個常數, 積分後變成隨時間線性累積的誤差 b * t.
# 用最小平方法擬合 huxi_vol(t) ~= c0 + c1 * t (線性趨勢),
# c1 即是流速的偏壓 (ml/sec), 再把線性趨勢從體積中扣除.
A = np.column_stack((np.ones_like(t), t))
c = la.lstsq(A, huxi_vol, rcond=None)[0]
trend = A @ c
huxi_vol_fixed = huxi_vol - trend

print(f'estimated flow bias = {c[1]:.4f} ml/sec  (mean of flow = {np.mean(huxi_vec):.4f})')
print(f'volume drift before correction: {huxi_vol[-1] - huxi_vol[0]:.1f} ml')
print(f'volume drift after  correction: {huxi_vol_fixed[-1] - huxi_vol_fixed[0]:.1f} ml')

plt.figure(dpi=figdpi)
plt.plot(t, huxi_vol, 'b')
plt.xlabel('time(sec)')
plt.ylabel('volume(ml)')
plt.title('before bias correction')
plt.show()

plt.figure(dpi=figdpi)
plt.plot(t, huxi_vol_fixed, 'r')
plt.xlabel('time(sec)')
plt.ylabel('volume(ml)')
plt.title('after bias correction')
plt.show()

