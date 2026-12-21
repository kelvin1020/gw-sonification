#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GW150914 双黑洞并合动画 + 同步引力波声音
画面慢放 SLOW 倍；音频=PN 旋进波形（不频移，f=25.7→251 Hz）
"""
import os, wave, struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
import matplotlib.font_manager as fm

OUT = os.path.expanduser("~/.openclaw/workspace/media/gw_anim")
FR = os.path.join(OUT, "frames")
os.makedirs(FR, exist_ok=True)

# ---------------- 物理 ----------------
c = 299792458.0
G = 6.67430e-11
Msun = 1.989e30
Mc = 28.6*Msun
M1, M2 = 36.0, 29.0
M_TOT = M1+M2
TMc = G*Mc/c**3

def f_pn(tau):
    return (1.0/np.pi)*(5.0/(256.0*tau))**(3.0/8.0)*TMc**(-5.0/8.0)

F_END = 251.0
U_MERGE = 0.419          # 真实秒（从 f=25.7Hz 到合并）
U_RD = 0.032             # 铃宕
U_TOTAL = U_MERGE + U_RD
SLOW = 36.0              # 画面慢放倍数
DUR = U_TOTAL*SLOW       # 16.2 s
FPS = 30
FADE = 1.0
T_TOTAL = DUR + FADE
NFRAMES = int(T_TOTAL*FPS)

print("DUR=%.2fs  frames=%d  SLOW=%.0f" % (DUR, NFRAMES, SLOW))

def tau_of(f):
    return (1.0/np.pi*(5.0/256.0)**(3.0/8.0)*TMc**(-5.0/8.0)/f)**(8.0/3.0)

TAU0 = tau_of(25.7)
print("check: f(tau0=%.4f)=%.1f Hz" % (TAU0, f_pn(TAU0)))

# ---------------- 时间轴数组（真实时间 u） ----------------
Nu = 12000
u = np.linspace(0, U_TOTAL, Nu)
f_gw = np.where(u < U_MERGE, f_pn(np.maximum(U_MERGE-u, 1e-6)), F_END)
amp = np.where(u < U_MERGE, (f_gw/F_END)**(2.0/3.0),
               np.exp(-(u-U_MERGE)/0.004))
amp = np.clip(amp, 0, 1)

f_orb = f_gw/2.0
a_sep = (G*M_TOT*Msun/(4*np.pi**2*f_orb**2))**(1.0/3.0)

# 轨道相位（真实时间累积）
dphi = 2*np.pi*f_orb*np.gradient(u)
phi_orb = np.cumsum(dphi)
phi_orb -= phi_orb[0]

# ---------------- 音频 ----------------
SR = 44100
Na = int(DUR*SR)
ta = np.arange(Na)/SR
ua = np.clip(ta/SLOW, 0, U_TOTAL)
# 插值
fg_a = np.interp(ua, u, f_gw)
am_a = np.interp(ua, u, amp)
# 相位：dphi/dtau = 2pi f_gw(u)
ph = 2*np.pi*np.cumsum(fg_a)/SR
sig = am_a*np.sin(ph)
sig = sig/np.max(np.abs(sig))*0.9
# 淡入淡出
nfi = int(0.03*SR); nfo = int(0.25*SR)
sig[:nfi] *= np.linspace(0, 1, nfi)
sig[-nfo:] *= np.linspace(1, 0, nfo)

# 补 FADE 秒静音在末尾
sig_full = np.concatenate([sig, np.zeros(int(FADE*SR))])
buf = bytearray()
for v in (np.clip(sig_full, -1, 1)*32767).astype(np.int16):
    buf += struct.pack('<hh', int(v), int(v))
with wave.open(os.path.join(OUT, "audio.wav"), 'wb') as fh:
    fh.setnchannels(2); fh.setsampwidth(2); fh.setframerate(SR)
    fh.writeframes(bytes(buf))
print("audio saved %.2fs" % (len(sig_full)/SR))

# ---------------- 画布 ----------------
plt.rcParams['font.family'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'dejavusans'
BG = '#070b14'
FG = '#d8dcea'
ACC = '#7aa2ff'

fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)

# 主轨道视图
axO = fig.add_axes([0.015, 0.075, 0.60, 0.85], facecolor='#05080f')
axO.set_aspect('equal')
axO.set_xticks([]); axO.set_yticks([])
for s in axO.spines.values():
    s.set_color('#1d2740')

VIEW = 1.55e6
axO.set_xlim(-VIEW, VIEW); axO.set_ylim(-VIEW, VIEW)

# 右侧
axP = fig.add_axes([0.655, 0.585, 0.325, 0.33], facecolor='#0a0f1c')   # chirp 曲线
axW = fig.add_axes([0.655, 0.085, 0.325, 0.22], facecolor='#0a0f1c')   # 波形

# ---------------- 星场 ----------------
rng = np.random.default_rng(7)
ns = 260
sx = rng.uniform(-VIEW, VIEW, ns)
sy = rng.uniform(-VIEW, VIEW, ns)
ss = rng.uniform(0.4, 2.2, ns)
axO.scatter(sx, sy, s=ss, c='#8fa0c8', alpha=0.55, zorder=1, linewidths=0)

# ---------------- 时空网格 ----------------
NG = 15                  # 每方向线数
NPTS = 90
gx = np.linspace(-VIEW, VIEW, NG)
gy = np.linspace(-VIEW, VIEW, NPTS)
GX, GY = np.meshgrid(gx, gy)
gx2 = np.linspace(-VIEW, VIEW, NPTS)
gy2 = np.linspace(-VIEW, VIEW, NG)
GX2, GY2 = np.meshgrid(gx2, gy2)

# LineCollection 每帧重建
lc = LineCollection([], linewidths=0.9)
axO.add_collection(lc)

# ---------------- 黑洞与轨迹 ----------------
bh1 = Circle((0, 0), 1e5, color='black', zorder=5)
bh2 = Circle((0, 0), 1e5, color='black', zorder=5)
gl1 = Circle((0, 0), 1.5e5, color='#ffb347', alpha=0.18, zorder=4)
gl2 = Circle((0, 0), 1.5e5, color='#ffb347', alpha=0.18, zorder=4)
for p in (gl1, gl2, bh1, bh2):
    axO.add_patch(p)
for p in (bh1, bh2):
    p.set_edgecolor('#ffd48a'); p.set_linewidth(1.4)

R1 = 1.06e5    # 36 Msun 视界
R2 = 0.86e5

trail1, = axO.plot([], [], color='#ffb347', lw=0.8, alpha=0.35, zorder=3)
trail2, = axO.plot([], [], color='#8ecaff', lw=0.8, alpha=0.35, zorder=3)

# ---------------- chirp 曲线 ----------------
tt_full = np.linspace(0, DUR, 400)
fg_line = np.interp(tt_full/SLOW, u, f_gw)
axP.plot(tt_full, fg_line, color='#4a6aff', lw=1.6, alpha=0.55)
axP.set_xlim(0, DUR); axP.set_ylim(0, 300)
axP.set_xlabel('时间 (s，慢放)', color=FG, fontsize=9)
axP.set_ylabel('f_GW (Hz)', color=FG, fontsize=9)
axP.tick_params(colors=FG, labelsize=8)
axP.grid(alpha=0.12, color='#445')
axP.set_title('引力波频率演化', color=FG, fontsize=11, pad=6)
pt_cur, = axP.plot([], [], 'o', color='#ffcc55', ms=5)
ln_cur = axP.axvline(0, color='#ffcc55', lw=0.7, alpha=0.4)

# ---------------- 波形示波器 ----------------
axW.set_xlim(-0.25, 0.25); axW.set_ylim(-1.05, 1.05)
axW.set_xticks([]); axW.set_yticks([])
for s in axW.spines.values():
    s.set_color('#1d2740')
axW.set_title('声波波形 (h(t))', color=FG, fontsize=10, pad=4)
osc_line, = axW.plot([], [], color='#5fe0c0', lw=0.9)

# ---------------- 文本 ----------------
fig.text(0.018, 0.955, 'GW150914', color='#ffffff', fontsize=22, fontweight='bold')
fig.text(0.175, 0.957, '双黑洞并合 · LIGO 首次直接探测的引力波', color='#9fb0d8', fontsize=12)
fig.text(0.018, 0.923,
         '36 M☉ + 29 M☉ → 62 M☉   ·   距离 410 Mpc (约 13 亿光年)   ·   时间放慢 36 倍',
         color='#6f7fa8', fontsize=9.5)

fig.text(0.018, 0.028, '时空网格形变已放大示意；视觉形变幅度与真实应变 h(t) 成正比',
         color='#5b6a90', fontsize=8)

# 读数面板
txt = fig.text(0.655, 0.405, '', color=FG, fontsize=10.5, va='top', linespacing=1.7,
               family='WenQuanYi Micro Hei Mono')

# ---------------- 每帧 ----------------
def rescale(x, y, hp, hx):
    dx = 0.5*(hp*x + hx*y)
    dy = 0.5*(hx*x - hp*y)
    return x+dx, y+dy

def frame(fi):
    t = fi/FPS
    uu = min(t/SLOW, U_TOTAL)
    k = np.searchsorted(u, uu)
    k = min(k, Nu-1)
    a_now = a_sep[k]
    ph_now = phi_orb[k]
    f_now = f_gw[k]
    am_now = amp[k]

    # ---- 网格形变 ----
    H = 0.50*am_now
    hpv = H*np.cos(2*ph_now)
    hxv = H*np.sin(2*ph_now)
    X1, Y1 = rescale(GX, GY, hpv, hxv)
    X2, Y2 = rescale(GX2, GY2, hpv, hxv)
    segs = []
    for i in range(NG):
        segs.append(np.column_stack([X1[:, i], Y1[:, i]]))
        segs.append(np.column_stack([X2[i, :], Y2[i, :]]))
    lc.set_segments(segs)
    lc.set_color('#3b50a8')
    lc.set_alpha(0.30+0.55*am_now)
    lc.set_linewidth(0.7+0.7*am_now)

    # ---- 黑洞位置 ----
    r1 = a_now*M2/M_TOT
    r2 = a_now*M1/M_TOT
    x1, y1 = r1*np.cos(ph_now), r1*np.sin(ph_now)
    x2, y2 = -r2*np.cos(ph_now), -r2*np.sin(ph_now)

    sc = 1.0 + 0.35*am_now     # 越近越"亮"
    for p, (xx, yy), rr in ((bh1, (x1, y1), R1), (bh2, (x2, y2), R2),
                            (gl1, (x1, y1), R1*1.6), (gl2, (x2, y2), R2*1.6)):
        p.center = (xx, yy)
        if p in (bh1, bh2):
            p.radius = rr
        else:
            p.radius = rr*1.0
    gl1.set_alpha(0.16*sc); gl2.set_alpha(0.16*sc)

    # 轨迹
    ntr = 220
    ks = np.arange(max(0, k-ntr*3), k+1)
    rr1 = a_sep[ks]*M2/M_TOT
    rr2 = a_sep[ks]*M1/M_TOT
    trail1.set_data(rr1*np.cos(phi_orb[ks]), rr1*np.sin(phi_orb[ks]))
    trail2.set_data(-rr2*np.cos(phi_orb[ks]), -rr2*np.sin(phi_orb[ks]))

    # ---- chirp 曲线 ----
    pt_cur.set_data([t], [f_now])
    ln_cur.set_xdata([t, t])

    # ---- 示波器 ----
    i0 = int(max(0, (t-0.25)*SR))
    i1 = int(min(len(sig_full), (t+0.25)*SR))
    if i1 > i0+10:
        seg = sig_full[i0:i1]
        xs = np.linspace(-0.25, 0.25, len(seg))
        osc_line.set_data(xs, seg)
    else:
        osc_line.set_data([], [])

    # ---- 读数 ----
    a_r = a_now/(2*G*M_TOT*Msun/c**2)
    left = max(0, U_MERGE-uu)
    lines = []
    lines.append('  f_GW   = %6.1f Hz' % f_now)
    lines.append('  f_orb  = %6.1f Hz' % (f_now/2))
    lines.append('  间距 a = %6.1f km' % (a_now/1e3))
    lines.append('        = %5.2f r_s(总)' % a_r)
    lines.append('  距合并 %7.3f s (真实)' % left)
    lines.append('')
    lines.append('  音频  = 引力波频率 (未移频)')
    lines.append('  画面  = 慢放 36 倍')

    if fi < NFRAMES-1:
        txt.set_text('\n'.join(lines))
    return

import time
t0 = time.time()
for fi in range(NFRAMES):
    frame(fi)
    fig.savefig(os.path.join(FR, "f%05d.png" % fi), dpi=100, facecolor=BG)
    if fi % 60 == 0:
        print("frame %d/%d  %.1fs" % (fi, NFRAMES, time.time()-t0), flush=True)
print("frames done %.1fs" % (time.time()-t0))
