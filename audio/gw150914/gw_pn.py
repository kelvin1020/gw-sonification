#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GW150914 完整波形 -> 纯音（后牛顿解析重建，物理自洽）
旋进: PN 律  f(tau) = (1/pi)(5/(256 tau))^(3/8) (G Mc/c^3)^(-5/8)
      Mc = 28.6 Msun (GW150914 实测啁啾质量)
      从 tau=0.42s 渲染到 tau_end 使 f=251 Hz
合并/铃宕: f=251 Hz, tau=4 ms (Abbott et al. 2016)
"""
import wave, struct, os
import numpy as np

OUT = "/home/yvette_claw/.openclaw/workspace/media/synth"
os.makedirs(OUT, exist_ok=True)

# -------- 物理常数 --------
c = 299792458.0
G = 6.67430e-11
Msun = 1.989e30
Mc = 28.6 * Msun
TMc = G * Mc / c**3

def f_pn(tau):
    """引力波频率，tau = 距合并的剩余时间（秒）"""
    return (1.0/np.pi) * (5.0/(256.0*tau))**(3.0/8.0) * TMc**(-5.0/8.0)

F_END = 251.0
TAU_RD = 0.004
TAU_START = 0.42

# 解出 f = 251 Hz 对应的 tau_end
# f = C * tau^(-3/8)  ->  tau = (C/f)^(8/3)
C = (1.0/np.pi) * (5.0/256.0)**(3.0/8.0) * TMc**(-5.0/8.0)
tau_end = (C/F_END)**(8.0/3.0)
print("tau_end = %.6f s  -> f = %.1f Hz" % (tau_end, f_pn(tau_end)))
print("f(tau=0.42) = %.1f Hz" % f_pn(TAU_START))

# -------- 旋进时间轴（距合并的 tau） --------
SR_OUT = 44100
SLOW = 12.0

# 用高分辨率时间网格生成旋进
n_ins = 400000
tau_grid = np.linspace(TAU_START, tau_end, n_ins)   # 递减
f_ins = f_pn(tau_grid)

# 幅度 ∝ f^(2/3)（PN 最低阶）
e_ins = (f_ins/F_END)**(2.0/3.0)
e_ins = 0.08 + 0.92*e_ins

# 时间：真实时刻 t = -tau
t_ins = -tau_grid

# -------- 铃宕 --------
dt = 1.0/SR_OUT/SLOW      # 真实时间步长
t_rd = np.arange(0.0, 8*TAU_RD, dt)
f_rd = np.full(len(t_rd), F_END)
e_rd = np.exp(-t_rd/TAU_RD) * 1.0      # 合并瞬间 amplitude 已归一到 1

# 拼接
t_real = np.concatenate([t_ins, t_rd])
f_all = np.concatenate([f_ins, f_rd])
e_all = np.concatenate([e_ins, e_rd])

print("total real duration: %.3f s (%.3f inspiral + %.3f ringdown)" % (
    t_real[-1]-t_real[0], t_ins[-1]-t_ins[0], t_rd[-1]-t_rd[0]))

# -------- 合成 --------
def build(shift, slow=SLOW, peak=0.88, fade_ms=30):
    dur = (t_real[-1]-t_real[0])*slow
    n = int(dur*SR_OUT)
    tt = np.linspace(0, dur, n)
    tr = tt/slow + t_real[0]
    f = np.interp(tr, t_real, f_all)
    e = np.interp(tr, t_real, e_all)
    ph = 2*np.pi*np.cumsum(f+shift)/SR_OUT
    s = e*np.sin(ph)
    nf = max(1, int(fade_ms*SR_OUT/1000))
    s[:nf] *= np.linspace(0, 1, nf)
    s[-nf:] *= np.linspace(1, 0, nf)
    mx = np.max(np.abs(s))
    return s*(peak/mx) if mx > 0 else s

def save(sig, name):
    buf = bytearray()
    for v in (np.clip(sig, -1, 1)*32767).astype(np.int16):
        buf += struct.pack('<hh', int(v), int(v))
    with wave.open(os.path.join(OUT, name), 'wb') as fh:
        fh.setnchannels(2); fh.setsampwidth(2); fh.setframerate(SR_OUT)
        fh.writeframes(bytes(buf))
    print("saved %-22s %5.2fs" % (name, len(sig)/SR_OUT))

for sh in (0, 300, 500):
    save(build(float(sh)), "gwphys_%03d.wav" % sh)

# 关键数值输出
print("\n--- 频率表 ---")
for tau in [0.42, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, tau_end]:
    print("  tau=%.4fs  f=%.1f Hz" % (tau, f_pn(max(tau, tau_end))))
print("DONE")
