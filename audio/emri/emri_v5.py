#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EMRI 声化 v5 —— 近心点辐照精确版
v4 问题复盘:
  1) NMAX=25 谐波截断 -> e=0.83 时爆发被削到 1/2.6
  2) K=12 对数压缩 -> 把爆发再次压平, 实测只剩 1.1 倍
修复:
  - NMAX 动态取到 Nyquist 允许的最大值 (最高 60)
  - 不做对数压缩, 只用温和软限幅
  - 按 RMS 归一化谐波能量, 让尖峰自然浮现
"""
import wave, struct, os
from math import lgamma
import numpy as np

OUT = "/home/yvette_claw/.openclaw/workspace/media/synth"
os.makedirs(OUT, exist_ok=True)

c = 299792458.0
G = 6.67430e-11
Msun = 1.989e30
M_SMBH = 1e6*Msun
Mc = 1000.0
TMc = G*Mc*Msun/c**3
R_S = 2*G*M_SMBH/c**2
R_ISCO = 3*R_S

def f_pn(tau):
    return (1.0/np.pi)*(5.0/(256.0*tau))**(3.0/8.0)*TMc**(-5.0/8.0)

def tau_of(f):
    return (1.0/np.pi*(5.0/256.0)**(3.0/8.0)*TMc**(-5.0/8.0)/f)**(8.0/3.0)

def a_semi(f_orb):
    return (G*M_SMBH/(4*np.pi**2*f_orb**2))**(1.0/3.0)

def e_limit(f_orb):
    return max(0.0, 1.0 - R_ISCO/a_semi(f_orb))

# ---- 稳定 Bessel（对数空间）----
def bj(n, x):
    n = abs(int(n)); x = abs(float(x))
    if n > 80:
        return 0.0
    s = 0.0
    for k in range(0, 220):
        lg = (2*k+n)*np.log(x/2.0) - lgamma(k+1) - lgamma(n+k+1)
        t = np.exp(lg)*(1.0 if k % 2 == 0 else -1.0)
        s += t
        if abs(t) < 1e-18*max(abs(s), 1e-30):
            break
    return s

def g_ne(n, e):
    ne = n*e
    J = lambda k: bj(k, ne)
    b1 = J(n-2) - 2*e*J(n-1) + (2.0/n)*J(n) + 2*e*J(n+1) - J(n+2)
    b2 = (1-e**2)*(J(n-2) - 2*J(n) + J(n+2))
    b3 = (4.0/(3.0*n**2))*J(n)
    return (n**4/32.0)*(b1**2 + b2**2 + b3**2)

# ---- 轨迹 ----
F_ISCO_GW = 2.2e-3
F_START_GW = 0.30e-3
TAU_END = tau_of(F_ISCO_GW)
TAU_START = tau_of(F_START_GW)

SR = 44100
DUR = 45.0
N = int(DUR*SR)
N_T = 4000
tau_pts = np.exp(np.linspace(np.log(TAU_START), np.log(TAU_END), N_T))
f_gw = f_pn(tau_pts)
f_orb_track = f_gw/2.0
t_track = (TAU_START-tau_pts)/(TAU_START-TAU_END)*DUR

e_peters = 0.85*(f_gw/F_START_GW)**(-19.0/18.0)
e_lim = np.array([e_limit(f) for f in f_orb_track])
e_track = np.clip(np.minimum(e_peters, e_lim), 0.02, 0.95)

print("真实跨度 %.0f 年" % ((TAU_START-TAU_END)/3.156e7))
print("e 采用: %.2f -> %.2f" % (e_track[0], e_track[-1]))

K = 240.0/F_ISCO_GW
tt = np.linspace(0, DUR, N)
f_orb = np.interp(tt, t_track, f_orb_track)*K
e_now = np.interp(tt, t_track, e_track)
print("轨道频率: %.1f -> %.1f Hz" % (f_orb[0], f_orb[-1]))

# ---- 动态谐波数 ----
NMAX = min(60, int(0.45*SR/f_orb[0]))
print("谐波数上限 NMAX = %d (受 Nyquist 与最低轨道频率约束)" % NMAX)

# 相位一次性累积
phases = []
nf_used = []
for n in range(1, NMAX+1):
    fn = n*f_orb
    clipped = np.any(fn > SR*0.45)
    if clipped:
        fn = np.clip(fn, 0, SR*0.45)
    nf_used.append(n)
    phases.append(2.0*np.pi*np.cumsum(fn)/SR)

# ---- 权重：sqrt(g)，按功率归一化 ----
BLOCK = int(0.15*SR)
centers = np.arange(0, N+BLOCK, BLOCK)
centers = centers[centers < N]
W = np.zeros((NMAX, len(centers)))
for i, ci in enumerate(centers):
    ev = float(e_now[ci])
    gs = np.array([g_ne(n, ev) for n in range(1, NMAX+1)])
    tot = gs.sum()
    W[:, i] = np.sqrt(gs/tot) if tot > 0 else 0.0

amp = np.zeros((NMAX, N))
idx = np.arange(N)
for n in range(NMAX):
    amp[n] = np.interp(idx, centers, W[n])

sig = np.zeros(N)
for n in range(NMAX):
    sig += amp[n]*np.sin(phases[n])

# ---- 慢包络（仅旋进增亮）----
env = np.interp(tt, t_track, (f_gw/F_ISCO_GW)**(2.0/3.0))
env = 0.35 + 0.65*env
sig *= env

# ---- 归一化：用 99.5 分位，保留尖峰 ----
absx = np.abs(sig)
p995 = np.percentile(absx, 99.5)
sig = sig/max(p995, 1e-9)*0.75
# 温和软限幅（只处理极少数超出 1.0 的尖峰）
sig = np.tanh(sig*0.9)/0.9

peak_ratio = np.max(np.abs(sig))/(np.median(np.abs(sig))+1e-12)
print("归一化后 峰/中位 = %.1f" % peak_ratio)

# 混响
for dms, g in [(29, 0.18), (53, 0.12), (97, 0.05)]:
    ds = int(dms*SR/1000)
    sig[ds:] += sig[:-ds]*g

mx = np.max(np.abs(sig))
sig = sig/mx*0.95 if mx > 0 else sig
nf = int(0.4*SR)
sig[:nf] *= np.linspace(0, 1, nf)
nt = int(1.2*SR)
sig[-nt:] *= np.linspace(1, 0, nt)

def save(s, name):
    buf = bytearray()
    for v in (np.clip(s, -1, 1)*32767).astype(np.int16):
        buf += struct.pack('<hh', int(v), int(v))
    with wave.open(os.path.join(OUT, name), 'wb') as fh:
        fh.setnchannels(2); fh.setsampwidth(2); fh.setframerate(SR)
        fh.writeframes(bytes(buf))
    print("saved %-32s %.2fs" % (name, len(s)/SR))

save(sig, "emri_v5_pericenter_fixed.wav")

# ---- 自检：分段爆发比 ----
print("\n分段爆发比（用 1.2 个轨道周期窗）:")
for a, b in [(0, 9), (9, 18), (18, 27), (27, 36), (36, 45)]:
    seg = sig[int(a*SR):int(b*SR)]
    fo = float(f_orb[int((a+b)/2*SR)])
    win = max(16, int(1.2/fo*SR))
    m = len(seg)//win
    if m < 2:
        continue
    e2 = np.sqrt(np.mean(seg[:m*win].reshape(m, win)**2, axis=1))
    print("  %2d-%2ds 轨道%.0fHz  峰/均=%.1f" % (a, b, fo, e2.max()/(e2.mean()+1e-12)))
print("DONE")
