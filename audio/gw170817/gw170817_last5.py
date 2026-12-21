#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GW170817 双中子星 —— 只保留最后 5 秒（真实时长）
tau: 5.0s -> 并合, 频率 ~67 Hz -> 1500 Hz
"""
import wave, struct, os
import numpy as np

OUT = "/home/yvette_claw/.openclaw/workspace/media/synth"
os.makedirs(OUT, exist_ok=True)

c = 299792458.0
G = 6.67430e-11
Msun = 1.989e30
Mc = 1.186
TMc = G * Mc * Msun / c**3

def f_pn(tau):
    return (1.0/np.pi) * (5.0/(256.0*tau))**(3.0/8.0) * TMc**(-5.0/8.0)

def tau_of(f):
    return (1.0/np.pi * (5.0/256.0)**(3.0/8.0) * TMc**(-5.0/8.0) / f)**(8.0/3.0)

F_MERGE = 1500.0
TAU_RD = 0.003
TAU_START = 5.0
TAU_END = tau_of(F_MERGE)

print("f(5s)=%.1f Hz   f_end=%.0f Hz @ tau=%.4fs" % (f_pn(TAU_START), F_MERGE, TAU_END))

SR_OUT = 44100
N_INS = 800000
tau_grid = np.linspace(TAU_START, TAU_END, N_INS)
f_ins = f_pn(tau_grid)
t_ins = -tau_grid

e_ins = (f_ins / F_MERGE) ** (2.0/3.0)
e_ins = 0.05 + 0.95 * e_ins

dt = 1.0 / SR_OUT
t_rd = np.arange(0.0, 6*TAU_RD, dt)
f_rd = np.full(len(t_rd), F_MERGE)
e_rd = np.exp(-t_rd / TAU_RD)

t_all = np.concatenate([t_ins, t_rd])
f_all = np.concatenate([f_ins, f_rd])
e_all = np.concatenate([e_ins, e_rd])

print("真实时长 = %.3f 秒" % (t_all[-1]-t_all[0]))

def build(peak=0.92, fade_ms=30):
    dur = t_all[-1] - t_all[0]
    n = int(dur * SR_OUT)
    tt = np.linspace(0, dur, n)
    tr = tt + t_all[0]
    f = np.interp(tr, t_all, f_all)
    e = np.interp(tr, t_all, e_all)
    ph = 2*np.pi*np.cumsum(f) / SR_OUT
    s = e * np.sin(ph)
    nf = max(1, int(fade_ms*SR_OUT/1000))
    s[:nf] *= np.linspace(0, 1, nf)
    s[-nf:] *= np.linspace(1, 0, nf)
    mx = np.max(np.abs(s))
    return s * (peak/mx) if mx > 0 else s

def save(sig, name):
    buf = bytearray()
    for v in (np.clip(sig, -1, 1)*32767).astype(np.int16):
        buf += struct.pack('<hh', int(v), int(v))
    with wave.open(os.path.join(OUT, name), 'wb') as fh:
        fh.setnchannels(2); fh.setsampwidth(2); fh.setframerate(SR_OUT)
        fh.writeframes(bytes(buf))
    print("saved %-32s %6.2fs" % (name, len(sig)/SR_OUT))

save(build(), "gw170817_last5s.wav")
print("DONE")
