#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EMRI 动画：10 M☉ 绕 10⁶ M☉ 超大质量黑洞，e=0.83，5 个近心点爆发
音频: emri_high_e_5cycles_loud.wav (24 s, 5 圈, 每圈 4.8 s, 近心点 2.4s+4.8k)
"""
import os, wave
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OUT = os.path.expanduser("~/.openclaw/workspace/media/gw_anim/emri")
os.makedirs(OUT, exist_ok=True)
FR = os.path.join(OUT, "frames")
os.makedirs(FR, exist_ok=True)

# ---------------- 常数 ----------------
c = 299792458.0
G = 6.67430e-11
Msun = 1.989e30
M_SMBH = 1e6*Msun
M_SMALL = 10.0*Msun
RS = 2*G*M_SMBH/c**2          # r_s = 2.954e9 m
A_RS = 18.0                   # 半长轴 (r_s)
ECC = 0.83
T_ORB = 4.8                   # 音频秒 / 圈
T_PERI0 = 2.4                 # 第一次近心点
FPS = 30
T_TOTAL = 24.0
NF = int(T_TOTAL*FPS)

print("r_s = %.3e m, a = %.1f r_s = %.2f AU" % (RS, A_RS, A_RS*RS/1.495978707e11))
T_REAL = 2*np.pi*np.sqrt((A_RS*RS)**3/(G*M_SMBH))
print("真实轨道周期 %.0f s = %.2f 小时; 压缩比 %.0f×" % (T_REAL, T_REAL/3600, T_REAL/T_ORB))

# ---------------- 轨道 ----------------
def solve_E(M, e):
    X = np.mod(M + np.pi, 2*np.pi) - np.pi
    E = X.copy()
    for _ in range(60):
        E = E - (E - e*np.sin(E) - X)/(1 - e*np.cos(E))
    return E

# 细时间网格（供轨迹用）
tf = np.arange(0, T_TOTAL+0.01, 0.01)
Mf = 2*np.pi*(tf - T_PERI0)/T_ORB
Ef = solve_E(Mf, ECC)
xf = A_RS*(np.cos(Ef) - ECC)
yf = A_RS*np.sqrt(1-ECC**2)*np.sin(Ef)

# 每帧
tt = np.arange(NF)/FPS
M_frame = 2*np.pi*(tt - T_PERI0)/T_ORB
E_frame = solve_E(M_frame, ECC)
x_frame = A_RS*(np.cos(E_frame) - ECC)
y_frame = A_RS*np.sqrt(1-ECC**2)*np.sin(E_frame)
r_frame = A_RS*(1 - ECC*np.cos(E_frame))          # r_s
v_frame = np.sqrt(0.5*(2.0/r_frame - 1.0/A_RS))    # v/c

# ---------------- 音频 + 包络 ----------------
ap = os.path.expanduser("~/.openclaw/workspace/media/synth/emri_high_e_5cycles_loud.wav")
w = wave.open(ap)
sr = w.getframerate(); n = w.getnframes()
snd = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64)/32768.0
snd = snd[::2]
win = int(0.04*sr)
m = len(snd)//win
env = np.sqrt((snd[:m*win].reshape(m, win)**2).mean(axis=1))
env = env/(env.max()+1e-30)
t_env = (np.arange(m)+0.5)*win/sr
print("audio %.1fs  env max %.2f  peaks %s" % (
    len(snd)/sr, env.max(), np.round(t_env[np.argsort(env)[-1]], 2)))

# ---------------- 画布 ----------------
plt.rcParams['font.family'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
BG = '#070b14'; FG = '#d8dcea'
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)

# 主轨道面板
axO = fig.add_axes([0.015, 0.075, 0.60, 0.85], facecolor='#05080f')
axO.set_aspect('equal')
axO.set_xlim(-38, 7.2); axO.set_ylim(-18, 18)
axO.set_xticks([]); axO.set_yticks([])
for s in axO.spines.values():
    s.set_color('#1d2740')

# 右侧: 包络 + 示波器
axP = fig.add_axes([0.655, 0.585, 0.325, 0.33], facecolor='#0a0f1c')
axW = fig.add_axes([0.655, 0.085, 0.325, 0.22], facecolor='#0a0f1c')

fig.text(0.018, 0.955, 'EMRI', color='#ffffff', fontsize=22, fontweight='bold')
fig.text(0.083, 0.957, '极端质量比旋进 · 10 M☉ 绕 10⁶ M☉ 超大质量黑洞', color='#9fb0d8', fontsize=12)
fig.text(0.018, 0.923,
         '偏心率 e = 0.83  ·  半长轴 a = 18 r_s  ·  真实轨道周期 1.9 小时  →  音频 4.8 秒（压缩 1390×）',
         color='#6f7fa8', fontsize=9.5)
fig.text(0.018, 0.028,
         '开普勒椭圆：近心点 3.06 r_s，紧贴 ISCO（3 r_s）· 网格/轨道为示意 · 音频 = 55 Hz 谐波列按 g(n,e) 加权合成，非直接频移',
         color='#5b6a90', fontsize=8)

# ---------------- 星场 + 椭圆 ----------------
rng = np.random.default_rng(11)
axO.scatter(rng.uniform(-38, 7.2, 420), rng.uniform(-18, 18, 420),
            s=rng.uniform(0.3, 1.8, 420), c='#8fa0c8', alpha=0.5, linewidths=0)

Ea = np.linspace(0, 2*np.pi, 600)
axO.plot(A_RS*(np.cos(Ea)-ECC), A_RS*np.sqrt(1-ECC**2)*np.sin(Ea),
         color='#2c3f78', lw=1.3, alpha=0.85, zorder=1)

# ISCO 虚线圆
axO.add_patch(Circle((0, 0), 3.0, fill=False, ls=(0, (4, 4)), lw=0.8,
                     edgecolor='#4a5a88', alpha=0.9, zorder=2))

# 近心点辐射环（可复用 6 个）
ring_events = [T_PERI0 + k*T_ORB for k in range(5)]
rings = []
for _ in range(5):
    rc = Circle((0, 0), 0.1, fill=False, lw=1.0, edgecolor='#6fa4ff', alpha=0.0, zorder=3)
    axO.add_patch(rc); rings.append(rc)

# 大黑洞
for rad, al in [(2.2, 0.07), (1.7, 0.10), (1.35, 0.16)]:
    axO.add_patch(Circle((0, 0), rad, color='#ffb347', alpha=al, zorder=4))
axO.add_patch(Circle((0, 0), 1.5, color='black', zorder=5))
axO.add_patch(Circle((0, 0), 1.55, fill=False, edgecolor='#ffcf8a', lw=1.2, alpha=0.9, zorder=6))

# 小黑洞 + 光晕
glow = Circle((0, 0), 0.9, color='#7fc8ff', alpha=0.2, zorder=7)
axO.add_patch(glow)
small = Circle((0, 0), 0.55, color='#d7f0ff', zorder=8)
axO.add_patch(small)
small.set_edgecolor('#ffffff'); small.set_linewidth(0.6)

trail, = axO.plot([], [], color='#5fa8ff', lw=1.4, alpha=0.75, zorder=3)

# ---------------- 包络面板 ----------------
axP.fill_between(t_env, 0, env, color='#4a6aff', alpha=0.55)
axP.plot(t_env, env, color='#7aa2ff', lw=1.2)
axP.set_xlim(0, T_TOTAL); axP.set_ylim(0, 1.05)
axP.set_title('近心点爆发（音频包络）', color=FG, fontsize=11, pad=6)
axP.set_xlabel('时间 (s)', color=FG, fontsize=9)
axP.tick_params(colors=FG, labelsize=8)
axP.grid(alpha=0.12, color='#445')
for s in axP.spines.values():
    s.set_color('#1d2740')
env_marker = axP.axvline(0, color='#ffcc55', lw=0.9, alpha=0.8)
env_dot, = axP.plot([0], [0], 'o', color='#ffcc55', ms=5)

# ---------------- 示波器 ----------------
axW.set_xlim(-0.05, 0.05); axW.set_ylim(-1.05, 1.05)
axW.set_xticks([]); axW.set_yticks([])
for s in axW.spines.values():
    s.set_color('#1d2740')
axW.set_title('声波波形（载波 55 Hz × 谐波）', color=FG, fontsize=10, pad=4)
osc, = axW.plot([], [], color='#5fe0c0', lw=0.9)

# ---------------- 读数 ----------------
txt = fig.text(0.655, 0.578, '', color=FG, fontsize=9.0, va='top', linespacing=1.45,
               family='WenQuanYi Micro Hei Mono')

def update(fi):
    t = fi/FPS
    k = min(fi, NF-1)
    x = x_frame[k]; y = y_frame[k]; r = r_frame[k]; v = v_frame[k]
    e_now = float(np.interp(t, t_env, env))

    # 小黑洞
    small.center = (x, y)
    small.set_radius(0.50 + 0.22*e_now)
    small.set_facecolor('#fff2c8' if e_now > 0.45 else '#d7f0ff')
    glow.center = (x, y)
    glow.set_radius(0.9 + 1.4*e_now)
    glow.set_alpha(0.14 + 0.40*e_now)

    # 轨迹
    i0 = max(0, int((t-1.9)/0.01))
    i1 = max(i0+2, int(t/0.01)+1)
    trail.set_data(xf[i0:i1], yf[i0:i1])
    trail.set_alpha(0.25 + 0.55*e_now)

    # 辐射环
    for ring, te in zip(rings, ring_events):
        age = t - te
        if 0 <= age < 2.4:
            ring.set_radius(2.0 + 10.0*age)
            ring.set_alpha(0.38*np.exp(-age/0.75))
        else:
            ring.set_alpha(0.0)

    # 包络标记
    env_marker.set_xdata([t, t])
    env_dot.set_data([t], [e_now])

    # 示波器
    i_a = int(max(0, (t-0.05)*sr))
    i_b = int(min(len(snd), (t+0.05)*sr))
    if i_b - i_a > 20:
        seg = snd[i_a:i_b]
        xs = np.linspace(-0.05, 0.05, len(seg))
        osc.set_data(xs, seg)
    else:
        osc.set_data([], [])

    # 读数
    cyc = min(5, int(t//T_ORB)+1)
    t_next = (T_PERI0 - t) % T_ORB
    if t < 0.05:
        t_next = T_PERI0
    lines = [
        '轨道（真实物理）',
        '  f_orb = 0.150 mHz   f_GW = 0.300 mHz',
        '  a = 18 r_s    e = 0.83',
        '此刻',
        '  r = %5.1f r_s     v = %4.2f c' % (r, v),
        '  第 %d/5 圈   距近心点 %4.2f s' % (cyc, t_next),
        '音频',
        '  55 Hz 基频 × 60 阶谐波',
        '  幅度 ∝ √g(n,e)，e=0.83',
    ]
    txt.set_text('\n'.join(lines))

import time
t0 = time.time()
for fi in range(NF):
    update(fi)
    fig.savefig(os.path.join(FR, "f%05d.png" % fi), dpi=100, facecolor=BG)
    if fi % 60 == 0:
        print("frame %d/%d  %.0fs" % (fi, NF, time.time()-t0), flush=True)
print("frames done %.0fs" % (time.time()-t0))
