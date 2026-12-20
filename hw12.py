# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 20:34:56 2026

@author: 
"""

from IPython import get_ipython
get_ipython().run_line_magic('reset', '-sf')

import numpy as np
import numpy.linalg as la
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal as dsp
import sklearn.decomposition as skd


N = 5000  # Do the ICA using just the first N samples.
# Load Abdominal and Direct Fetal ECG Database from PhysioNet (adfecgdb)
r01 = pd.read_csv('data/adfecgdb_r01.csv').to_numpy(dtype=np.float64)[0:N]
# woman 'r01' has 5 channels at 1000 Hz:
# V1, V2, V3, V4: abdominal ecgs (Mixed signals)
# V5: direct fetal scalp sCG (Ground Truth)
V1, V2, V3, V4, V5 = r01[:,0], r01[:,1], r01[:,2], r01[:,3], r01[:,4]

fs = 1000 # sample frequency
t = np.arange(N) / fs

fig, axes = plt.subplots(5, 1, figsize=(11, 8), sharex=True)
axes[0].plot(t, V1, color='dimgray')
axes[0].set_title("Abdominal Channel: V1 (mother + fetus)")
axes[1].plot(t, V2, color='slategray')
axes[1].set_title("Abdominal Channel: V2 (mother + fetus)")
axes[2].plot(t, V3, color='tab:blue')
axes[2].set_title("Abdominal Channel: V3 (mother + fetus)")
axes[3].plot(t, V4, color='tab:red')
axes[3].set_title("Abdominal Channel; V4 (mother + fetus)")
axes[4].plot(t, V5, color='tab:green')
axes[4].set_title("Fetal Scalp ECG: V5")
axes[4].set_xlabel("Time (seconds)")
plt.tight_layout()
plt.show()


V1_V4 = np.stack((V1, V2, V3, V4), axis=1)

# Pre-processing (Bandpass + 50 Hz Powerline Notch)
# Bandpass filter (1 - 100 Hz) to remove baseline wander and high-freq noise
b, a = dsp.butter(4, [2, 100], btype='bandpass', fs=fs, output='ba')
V1_V4 = dsp.filtfilt(b, a, V1_V4, axis=0)


# write your code here
# ICA: V1_V4 (N x 4) = S (N x 4) @ mixing^T, 還原獨立成分 S
ica = skd.FastICA(n_components=4, random_state=42, max_iter=1000, tol=1e-4)
S = ica.fit_transform(V1_V4)          # N x 4 independent components
A_mix = ica.mixing_                   # 4 x 4 mixing matrix

# ICA 無法決定成分的大小與正負號: 標準化成單位變異數, 並讓 QRS 尖峰朝上
S = S / np.std(S, axis=0)
for k in range(S.shape[1]):
    if S[np.argmax(np.abs(S[:, k])), k] < 0:
        S[:, k] = -S[:, k]


def heart_rate(sig, fs):
    # 用 R 波尖峰估計心率 (bpm), 尖峰間距至少 0.25 秒 (心率上限 240 bpm)
    peaks, _ = dsp.find_peaks(sig, height=3.0, distance=int(0.25 * fs))
    if len(peaks) < 2:
        return 0.0
    return 60.0 * fs / np.median(np.diff(peaks))


# 辨識成分 (不使用 V5):
#   胎兒心率約 110~160 bpm, 比母體 (60~100 bpm) 快 => 心率最高者為胎兒
#   母體心電圖在腹部電極的振幅最大 => 剩下成分中混合權重最大者為母體
bpm = np.array([heart_rate(S[:, k], fs) for k in range(S.shape[1])])
mix_norm = la.norm(A_mix, axis=0)
fetus_idx = int(np.argmax(bpm))
others = [k for k in range(S.shape[1]) if k != fetus_idx]
mother_idx = others[int(np.argmax(mix_norm[others]))]
rest_idx = [k for k in others if k != mother_idx]

# 用 V5 (胎兒頭皮心電圖, ground truth) 驗證
V5_f = dsp.filtfilt(b, a, V5)
for k in range(S.shape[1]):
    tag = 'fetus' if k == fetus_idx else 'mother' if k == mother_idx else ''
    corr = np.corrcoef(S[:, k], V5_f)[0, 1]
    print(f'IC {k}: heart rate = {bpm[k]:6.1f} bpm, |mixing| = {mix_norm[k]:6.2f}, '
          f'corr with V5 = {corr:+.3f}  {tag}')
print(f'fetal heart rate from V5 (reference) = {heart_rate(V5_f / np.std(V5_f), fs):.1f} bpm')

order = rest_idx + [fetus_idx, mother_idx]
titles = [f'After ICA: Channel {k + 1}' for k in rest_idx] + \
         ['After ICA: Fetus', 'After ICA: Mother']
colors = ['dimgray', 'slategray', 'tab:blue', 'tab:red']

fig, axes = plt.subplots(5, 1, figsize=(11, 8), sharex=True)
for ax, k, title, color in zip(axes, order, titles, colors):
    ax.plot(t, S[:, k], color=color)
    ax.set_title(title)
axes[4].plot(t, V5, color='tab:green')
axes[4].set_title("Fetal Scalp ECG: Reference")
axes[4].set_xlabel("Time (seconds)")
plt.tight_layout()
plt.show()