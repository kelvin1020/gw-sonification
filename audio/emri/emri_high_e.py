#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EMRI 高偏心率段 —— 5 个轨道周期，24 秒
物理取舍（诚实标注）:
  真实: f_orb=0.150 mHz, 5 周期 = 9.3 小时, 完全不可听
  解耦: 包络按真实近心点爆发形状, 载波抬到可听频段
        两者内部比例关系各自保持正确 (谐波比、脉冲形状)
"""
import wave, struct, os
from math import lgamma
import numpy as np

OUT = "/home/yvette_claw/.openclaw/workspace/media/synth"
os.makedirs(OUT, exist_ok=True)

# ================= 物理参数 =================
c = 299792458.0
G = 6.67430e-11
Msun = 1.989e30
M_SMBH = 1e6*Msun
R_S = 2*G*M_SMBH/c**2
R_ISCO = 3*R_S

F_ORB = 0.150e-3          # 高偏心率段轨道频率
A_SEMI = (G*M_SMBH/(4*np.pi**2*F_ORB**2))**(1.0/3.0)
E_MAX = 1.0 - R_ISCO/A_SEMI
E_USE = min(0.83, E_MAX)
print("f_orb = %.3f mHz" % (F_ORB*1e3))
print("轨道半长轴 a = %.1f r_s" % (A_SEMI/R_S))
print("ISCO 约束 e_max = %.3f -> 采用 e = %.3f" % (E_MAX, E_USE))

# ================= Bessel / g(n,e) =================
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

NMAX = 60
g_vals = np.array([g_ne(n, E_USE) for n in range(1, NMAX+1)])
p_norm = g_vals/g_vals.sum()
amp_n = np.sqrt(p_norm)                 # 振幅 = sqrt(功率)

print("谐波功率分布: n=1..60")
print("  峰值谐波 n=%d (占 %.1f%%)" % (np.argmax(g_vals)+1, 100*p_norm.max()))
print("  前5阶占比: %s" % np.round(p_norm[:5]*100, 1))

# ================= 1) 近心点包络（一个周期）=================
# 全部谐波同相 -> 近心点处相干叠加形成尖峰
NPH = 20000
Phi = np.linspace(0, 2*np.pi, NPH, endpoint=False)
prof = np.zeros(NPH)
for n in range(1, NMAX+1):
    prof += amp_n[n-1]*np.cos(n*Phi)
prof -= prof.min()
prof /= prof.max()
# 轻度平滑，避免数字尖刺
k = 31
prof = np.convolve(np.append(prof, prof[:k]), np.ones(k)/k, mode='same')[:NPH]
prof /= prof.max()
print("包络峰/均 = %.1f" % (prof.max()/(prof.mean()+1e-12)))

# ================= 2) 载波音色（谐波比保持）=================
SR = 44100
N_CYC = 5
DUR = 24.0                      # 5 周期 -> 每周期 4.8 s
T_ORB = DUR/N_CYC
F0 = 55.0                       # A1 载波基频
print("音频: %d 周期 / %.1f s -> 包络 %.3f Hz" % (N_CYC, DUR, 1/T_ORB))
print("载波 f0 = %.0f Hz, 最高谐波 n=60 -> %.0f Hz" % (F0, F0*NMAX))

N = int(DUR*SR)
tt = np.arange(N)/SR
phi_orb = ((tt/T_ORB) + 0.5) % 1.0   # 相移半周期：首个脉冲落在 2.4s，避免被淡入切掉

# 脉冲包络：按轨道相位查表
env = np.interp(phi_orb, np.linspace(0, 1, NPH, endpoint=False), prof)

# 载波：60 阶谐波，相位对齐（全部在相位0相干）
carrier = np.zeros(N)
for n in range(1, NMAX+1):
    fn = n*F0
    if fn > SR*0.45:
        break
    carrier += amp_n[n-1]*np.sin(2*np.pi*fn*tt)

carrier /= np.max(np.abs(carrier))

sig = carrier*env

# ================= 3) 后处理 =================
# 极点极短，加入微混响增加空间感
for dms, g in [(37, 0.18), (67, 0.11), (113, 0.05)]:
    ds = int(dms*SR/1000)
    sig[ds:] += sig[:-ds]*g

mx = np.max(np.abs(sig))
sig = sig/mx*0.90 if mx > 0 else sig
nf = int(0.25*SR)
sig[:nf] *= np.linspace(0, 1, nf)
nt = int(0.8*SR)
sig[-nt:] *= np.linspace(1, 0, nt)

def save(s, name):
    buf = bytearray()
    for v in (np.clip(s, -1, 1)*32767).astype(np.int16):
        buf += struct.pack('<hh', int(v), int(v))
    with wave.open(os.path.join(OUT, name), 'wb') as fh:
        fh.setnchannels(2); fh.setsampwidth(2); fh.setframerate(SR)
        fh.writeframes(bytes(buf))
    print("saved %-34s %.2fs" % (name, len(s)/SR))

save(sig, "emri_high_e_5cycles.wav")

# ================= 自检 =================
win = int(0.005*SR)
m = N//win
ev = np.sqrt(np.mean(sig[:m*win].reshape(m, win)**2, axis=1))
d = np.diff(ev)
pk = [i+1 for i in range(len(d)-1) if d[i] > 0 and d[i+1] <= 0 and ev[i+1] > ev.mean()*1.5]
print("\n检出脉冲 %d 个（期望 %d）" % (len(pk), N_CYC))
if len(pk) > 1:
    gaps = np.diff(pk)*0.005
    print("脉冲间隔中位 %.2f s（期望 %.2f s）" % (np.median(gaps), T_ORB))
print("脉冲峰/均 = %.1f" % (np.percentile(ev, 99.5)/(ev.mean()+1e-12)))
print("DONE")
