#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GW170817 双中子星并合动画 + 同步声音（修订版）
修正:
  1) 圈数统计只计旋进段（真实 295 圈），并合后冻结
  2) 画面旋转做减速示意（显示 40 圈），并明确标注；音频/数值保持真实
  3) 示波器窗长自适应（固定显示约 4 个波周期），不再是近乎平线
  4) 右侧文字块重排，消除与上图 x 轴标签的挤压
"""
import os, wave, struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from matplotlib.collections import LineCollection

OUT = os.path.expanduser("~/.openclaw/workspace/media/gw_anim/bns")
os.makedirs(OUT, exist_ok=True)
FR = os.path.join(OUT, "frames")
os.makedirs(FR, exist_ok=True)

# ---------------- 物理 ----------------
c = 299792458.0
G = 6.67430e-11
Msun = 1.989e30
M1, M2 = 1.46, 1.27
MT = M1 + M2
MC = 1.186
TMc = G*MC*Msun/c**3

def f_pn(tau):
    return (1.0/np.pi)*(5.0/(256.0*tau))**(3.0/8.0)*TMc**(-5.0/8.0)

def tau_of(f):
    return (1.0/np.pi*(5.0/256.0)**(3.0/8.0)*TMc**(-5.0/8.0)/f)**(8.0/3.0)

TAU_START = 5.0
F_MERGE = 1500.0
TAU_END = tau_of(F_MERGE)
DUR_INSP = 22.0
DUR_POST = 2.0
DUR = DUR_INSP + DUR_POST
FPS = 30
NF = int(DUR*FPS)

print("tau_end=%.5f s   f(5s)=%.1f Hz" % (TAU_END, f_pn(TAU_START)))

tv = np.arange(NF)/FPS
u = TAU_START - (TAU_START-TAU_END)*np.minimum(tv, DUR_INSP)/DUR_INSP
u = np.clip(u, TAU_END, TAU_START)
post = tv > DUR_INSP

f_gw = np.where(post, F_MERGE, f_pn(u))
amp = (f_gw/F_MERGE)**(2.0/3.0)
amp = np.where(post, np.exp(-(tv-DUR_INSP)/0.55), amp)
amp = np.clip(amp, 0, 1)

f_orb = f_gw/2.0
a_m = (G*MT*Msun/(4*np.pi**2*f_orb**2))**(1.0/3.0)
a_km = a_m/1e3

R_KM = 12.0                    # 中子星半径（约 12 km，物理常数）
print("R_NS=%.1f km  并合瞬间 a=%.1f km = %.2f R_NS" % (
    R_KM, float(a_km[int(DUR_INSP*FPS)-1]), float(a_km[int(DUR_INSP*FPS)-1])/R_KM))

# 真实轨道相位（只积分旋进段）
dphi = 2*np.pi*f_orb
dphi = np.where(post, 0.0, dphi)
phi_real = np.cumsum(dphi)*((TAU_START-TAU_END)/DUR_INSP)/FPS
REV_REAL = phi_real[-1]/(2*np.pi)
K_VIS = 40.0/REV_REAL
phi_vis = phi_real*K_VIS       # 画面旋转相位（每秒约 1.8 圈）
print("真实圈数 = %.1f   K_VIS = %.4f   显示 %.0f 圈" % (REV_REAL, K_VIS, 40))

# ---------------- 音频 ----------------
SR = 44100
Na = int(DUR*SR)
ta = np.arange(Na)/SR
ua = TAU_START - (TAU_START-TAU_END)*np.minimum(ta, DUR_INSP)/DUR_INSP
ua = np.clip(ua, TAU_END, TAU_START)
posta = ta > DUR_INSP
fa = np.where(posta, F_MERGE, f_pn(ua))
aa = (fa/F_MERGE)**(2.0/3.0)*np.where(posta, np.exp(-(ta-DUR_INSP)/0.55), 1.0)
ph = 2*np.pi*np.cumsum(fa)/SR
sig = aa*np.sin(ph)
sig = sig/np.max(np.abs(sig))*0.9
nf = int(0.05*SR); sig[:nf] *= np.linspace(0, 1, nf)
nfo = int(0.5*SR); sig[-nfo:] *= np.linspace(1, 0, nfo)
buf = bytearray()
for v in (np.clip(sig, -1, 1)*32767).astype(np.int16):
    buf += struct.pack('<hh', int(v), int(v))
with wave.open(os.path.join(OUT, "audio.wav"), 'wb') as fh:
    fh.setnchannels(2); fh.setsampwidth(2); fh.setframerate(SR)
    fh.writeframes(bytes(buf))
print("audio %.2fs saved" % (len(sig)/SR))

# ---------------- 画布 ----------------
plt.rcParams['font.family'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
BG = '#070b14'; FG = '#d8dcea'
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)

axO = fig.add_axes([0.015, 0.075, 0.60, 0.85], facecolor='#05080f')
axO.set_aspect('equal')
axO.set_xticks([]); axO.set_yticks([])
for s in axO.spines.values():
    s.set_color('#1d2740')

axP = fig.add_axes([0.655, 0.615, 0.325, 0.30], facecolor='#0a0f1c')
axW = fig.add_axes([0.655, 0.075, 0.325, 0.175], facecolor='#0a0f1c')

fig.text(0.018, 0.955, 'GW170817', color='#ffffff', fontsize=22, fontweight='bold')
fig.text(0.155, 0.957, '双中子星并合 · LIGO/Virgo 首次探测到', color='#9fb0d8', fontsize=12)
fig.text(0.018, 0.923,
         '1.46 M☉ + 1.27 M☉ → 并合    ·    距离 40 Mpc（1.3 亿光年）    ·    取最后 5 秒旋进（慢放 4.4×）',
         color='#6f7fa8', fontsize=9.5)
fig.text(0.018, 0.028,
         '真实间距/频率/潮汐形变为物理值；画面内两星旋转为示意（真实 295 圈 → 显示 40 圈），音频与读数保持真实。网格形变幅度为示意。',
         color='#5b6a90', fontsize=8)

# 星场
rng = np.random.default_rng(5)
axO.scatter(rng.uniform(-1, 1, 380), rng.uniform(-1, 1, 380),
            s=rng.uniform(0.3, 1.8, 380), c='#8fa0c8', alpha=0.42, linewidths=0,
            transform=axO.transAxes, zorder=0.5)

# 网格（单位圆坐标，随视野缩放）
NG = 13; NPTS = 70
gx = np.linspace(-1, 1, NG); gy = np.linspace(-1, 1, NPTS)
GX, GY = np.meshgrid(gx, gy)
GX2, GY2 = np.meshgrid(np.linspace(-1, 1, NPTS), np.linspace(-1, 1, NG))
lc = LineCollection([], linewidths=0.8)
axO.add_collection(lc)

e1 = Ellipse((0, 0), 2*R_KM, 2*R_KM, facecolor='#bfe6ff', edgecolor='#eaf6ff', lw=0.6, zorder=6)
e2 = Ellipse((0, 0), 2*R_KM, 2*R_KM, facecolor='#ffd9b0', edgecolor='#fff0d8', lw=0.6, zorder=6)
axO.add_patch(e1); axO.add_patch(e2)

g1 = Ellipse((0, 0), 4*R_KM, 4*R_KM, facecolor='#7fb8ff', alpha=0.10, zorder=4)
g2 = Ellipse((0, 0), 4*R_KM, 4*R_KM, facecolor='#ffb066', alpha=0.10, zorder=4)
axO.add_patch(g1); axO.add_patch(g2)

flash = Circle((0, 0), 1.0, facecolor='#ffffff', alpha=0.0, zorder=8)
axO.add_patch(flash)

trail1, = axO.plot([], [], color='#5fa8ff', lw=0.8, alpha=0.5, zorder=3)
trail2, = axO.plot([], [], color='#ffb066', lw=0.8, alpha=0.5, zorder=3)

# ---------------- 频率曲线 ----------------
axP.plot(tv, f_gw, color='#4a6aff', lw=1.5, alpha=0.55)
axP.set_xlim(0, DUR); axP.set_ylim(0, 1650)
axP.set_xlabel('时间 (s)', color=FG, fontsize=8.5, labelpad=2)
axP.set_ylabel('f_GW (Hz)', color=FG, fontsize=8.5)
axP.tick_params(colors=FG, labelsize=7.5)
axP.grid(alpha=0.12, color='#445')
axP.set_title('引力波频率：74 → 1500 Hz', color=FG, fontsize=11, pad=5)
for s in axP.spines.values():
    s.set_color('#1d2740')
pt_cur, = axP.plot([], [], 'o', color='#ffcc55', ms=4.5)
ln_cur = axP.axvline(0, color='#ffcc55', lw=0.7, alpha=0.4)

# ---------------- 示波器 ----------------
axW.set_xlim(-1, 1); axW.set_ylim(-1.05, 1.05)
axW.set_xticks([]); axW.set_yticks([])
for s in axW.spines.values():
    s.set_color('#1d2740')
axW.set_title('声波波形（未移频，显示约 4 个周期）', color=FG, fontsize=9.5, pad=4)
osc, = axW.plot([], [], color='#5fe0c0', lw=0.9)

txt = fig.text(0.655, 0.585, '', color=FG, fontsize=8.5, va='top', linespacing=1.5,
               family='WenQuanYi Micro Hei Mono')

def deform_xy(X, Y, hp, hx):
    return X + 0.5*(hp*X + hx*Y), Y + 0.5*(hx*X - hp*Y)

def update(fi):
    t = fi/FPS
    k = min(fi, NF-1)
    a = float(a_km[k])
    fg = float(f_gw[k])
    ph_vis = float(phi_vis[k])
    ph_real = float(phi_real[k])
    A = float(amp[k])

    a_at = max(a, 2*R_KM)
    View = 1.35*a_at*1.6
    axO.set_xlim(-View, View); axO.set_ylim(-View, View)

    H = 0.16*A
    hpv = H*np.cos(2*ph_vis); hxv = H*np.sin(2*ph_vis)
    X1, Y1 = deform_xy(GX, GY, hpv, hxv)
    X2, Y2 = deform_xy(GX2, GY2, hpv, hxv)
    segs = []
    for i in range(NG):
        segs.append(np.column_stack([X1[:, i]*View, Y1[:, i]*View]))
        segs.append(np.column_stack([X2[i, :]*View, Y2[i, :]*View]))
    lc.set_segments(segs)
    lc.set_color('#3b50a8')
    lc.set_alpha(0.20 + 0.45*A)
    lc.set_linewidth(0.55 + 0.45*A)

    r1 = a*M2/MT
    r2 = a*M1/MT
    x1, y1 = r1*np.cos(ph_vis), r1*np.sin(ph_vis)
    x2, y2 = -r2*np.cos(ph_vis), -r2*np.sin(ph_vis)

    if not post[k]:
        s = 1.0 + 0.8*(2*R_KM/a_at)**3
        ang1 = np.degrees(np.arctan2(y1, x1))
        ang2 = np.degrees(np.arctan2(y2, x2))
        for el, (xx, yy), ang in ((e1, (x1, y1), ang1), (e2, (x2, y2), ang2)):
            el.center = (xx, yy)
            el.width = 2*R_KM*s
            el.height = 2*R_KM/np.sqrt(s)
            el.angle = ang
            el.set_alpha(1.0)
        g1.center = (x1, y1); g2.center = (x2, y2)
        g1.set_alpha(0.10); g2.set_alpha(0.10)
    else:
        for el in (e1, e2, g1, g2):
            el.set_alpha(0.0)

    if post[k]:
        age = t - DUR_INSP
        flash.set_radius((2.2 + 5.0*age)*R_KM)
        flash.set_alpha(max(0.0, 0.6*np.exp(-age/0.5)))
        flash.center = (0, 0)
    else:
        flash.set_alpha(0.0)

    # 轨迹：画最近 120 帧的螺旋
    i0 = max(0, k-120); i1 = k+1
    if i1 - i0 > 2:
        px1 = a_km[i0:i1]*M2/MT*np.cos(phi_vis[i0:i1])
        py1 = a_km[i0:i1]*M2/MT*np.sin(phi_vis[i0:i1])
        px2 = -a_km[i0:i1]*M1/MT*np.cos(phi_vis[i0:i1])
        py2 = -a_km[i0:i1]*M1/MT*np.sin(phi_vis[i0:i1])
        trail1.set_data(px1, py1); trail2.set_data(px2, py2)
        trail1.set_alpha(0.15 + 0.45*A); trail2.set_alpha(0.15 + 0.45*A)

    pt_cur.set_data([t], [fg])
    ln_cur.set_xdata([t, t])

    # 示波器：自适应窗口，显示约 4 个周期
    half = 2.0/max(fg, 1.0)
    i_a = int(max(0, (t-half)*SR)); i_b = int(min(len(sig), (t+half)*SR))
    if i_b - i_a > 20:
        seg2 = sig[i_a:i_b]
        osc.set_data(np.linspace(-1, 1, len(seg2)), seg2)
    else:
        osc.set_data([], [])

    rev = ph_real/(2*np.pi)
    v = np.sqrt(G*MT*Msun/a_m[k])/c
    if post[k]:
        lines = [
            '  f_GW  = %7.1f Hz' % fg,
            '  f_orb = %7.1f Hz' % (fg/2),
            '  ———  已 并 合  ———',
            '  真实旋进共 %.0f 圈' % REV_REAL,
            '  画面显示 40 圈（示意）',
            '',
            '  并合后：频率冻结 1500 Hz',
            '  振幅指数衰减（示意）',
            '',
            '  声音 = f_GW，未移频',
        ]
    else:
        lines = [
            '  f_GW   = %6.1f Hz' % fg,
            '  f_orb  = %6.1f Hz' % (fg/2),
            '  间距 a = %5.1f km' % a,
            '         = %4.1f R_NS' % (a/(2*R_KM)),
            '  v/c    = %.3f' % v,
            '  距并合 tau = %.4f s' % u[k],
            '  已绕过 %5.1f 圈（真实）' % rev,
            '  潮汐拉伸 ×%.2f' % (1.0 + 0.8*(2*R_KM/a_at)**3),
            '',
            '  声音 = f_GW，未移频',
        ]
    txt.set_text('\n'.join(lines))

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "resume":
        import time
        start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        t0 = time.time()
        for fi in range(start, NF):
            update(fi)
            fig.savefig(os.path.join(FR, "f%05d.png" % fi), dpi=100, facecolor=BG)
            if fi % 60 == 0:
                print("frame %d/%d  %.0fs" % (fi, NF, time.time()-t0), flush=True)
        print("frames done %.0fs" % (time.time()-t0))
    elif len(sys.argv) > 1 and sys.argv[1] == "preview":
        for fi in [0, 300, 600, 655, 670, 700]:
            update(fi)
            fig.savefig(os.path.join(OUT, "preview_%05d.png" % fi), dpi=100, facecolor=BG)
        print("previews saved")
    else:
        import time
        t0 = time.time()
        for fi in range(NF):
            update(fi)
            fig.savefig(os.path.join(FR, "f%05d.png" % fi), dpi=100, facecolor=BG)
            if fi % 60 == 0:
                print("frame %d/%d  %.0fs" % (fi, NF, time.time()-t0), flush=True)
        print("frames done %.0fs" % (time.time()-t0))
