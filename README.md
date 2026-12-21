# Gravitational Wave Sonification

把引力波的声音"画"出来——用物理公式重建三种不同的引力波源，同时生成可听的音频和带物理量标注的动画。

Everything here is computed from first principles with the published source parameters (GWOSC / Abbott et al.). No external audio samples, no black-box tools — just Python + numpy + matplotlib + ffmpeg.

## 三种源

| | 声源 | 质量 | 频段 | 时长 | 视频 |
|---|---|---|---|---|---|
| **GW150914** | 双黑洞并合 | 36 + 29 M☉ | 25.7 → 251 Hz | 0.45 s（画面慢放 36×） | [gw150914_anim.mp4](videos/gw150914_anim.mp4) |
| **GW170817** | 双中子星并合 | 1.46 + 1.27 M☉ | 74 → 1500 Hz | 最后 5 s（慢放 4.4×） | [gw170817_anim.mp4](videos/gw170817_anim.mp4) |
| **EMRI** | 极端质量比旋进 | 10 M☉ 绕 10⁶ M☉ | 0.15–1.1 mHz（×109091 映射） | 真实 506 年 → 24 s | [emri_anim.mp4](videos/emri_anim.mp4) |

## 物理方法

**旋进（inspiral）** 用后牛顿（PN）公式：

$$f(\tau) = \frac{1}{\pi}\left(\frac{5}{256\tau}\right)^{3/8}\left(\frac{G\mathcal{M}_c}{c^3}\right)^{-5/8}$$

- GW150914：Mc = 28.6 M☉，啁啾质量取自 GWOSC 元数据
- GW170817：Mc = 1.186 M☉，距离 40 Mpc
- EMRI：Mc = 1000 M☉，轨道偏心率 e = 0.83，a = 18 r_s

**幅度** 用 PN 最低阶 h ∝ f^(2/3)。

**铃宕（ringdown）**：GW150914 用 f = 251 Hz、τ = 4 ms（Abbott et al. 2016）。

**EMRI 谐波**：偏心轨道按 Peters & Mathews (1963) 的 g(n,e) 分布加权，e 按 Peters (1964) 的圆化律随旋进衰减（从 0.83 到 0.10），谐波到 60 阶。近心点爆发是谐波相干叠加自动产生的，不是人为调制。

## 三个源的"移频"各不一样（关键）

- **GW150914**：加法平移 `+300 Hz`。单一滑音，加法平移安全。
- **GW170817**：**不移频**。双中子星频率本来就在人耳区（74–1500 Hz）。
- **EMRI**：乘法缩放 `×109091`（0.15 mHz → 16.4 Hz）。因为 EMRI 有 60 阶谐波，加法平移会破坏 1:2:3… 的谐波比。

## 复现

```bash
# 1. 音频
python3 audio/gw150914/gw_pn.py          # → gw150914 旋进（PN 重建）
python3 audio/gw170817/gw170817_last5.py # → 最后 5 秒
python3 audio/emri/emri_v5.py            # → EMRI 完整 45 s
python3 audio/emri/emri_high_e.py        # → 高偏心率 5 周期 24 s

# 2. 动画（需要系统有 WenQuanYi Micro Hei 中文字体）
python3 anim/gw150914/render.py
python3 anim/gw170817/render_bns.py
python3 anim/emri/render_emri.py

# 3. 合成视频
ffmpeg -y -framerate 30 -i frames/f%05d.png -i audio.wav \
       -c:v libx264 -pix_fmt yuv420p -crf 20 -c:a aac -b:a 192k -shortest out.mp4
```

依赖：`python3-numpy`, `python3-matplotlib`, `ffmpeg`, 中文字体（`fonts-wqy-microhei`）。在树莓派 4B 上能跑（渲染 720 帧约 4–6 分钟）。

## 数据来源

- 事件参数：GWOSC（https://gwosc.org/），GW150914、GW170817 的元数据
- 公式：Peters & Mathews (1963)、Peters (1964)、Abbott et al. (2016) 等
- 原始应变数据：GWOSC 4 kHz / 16 kHz HDF5 & txt（本项目**未**直接读取原始应变，全部用参数重建——原因见下）

## 诚实声明

**这些音频是"按真实参数 + 正确物理公式重建的波形"，不是"从噪声里逐点提取的信号"。**

我们试过从 GWOSC 原始数据逐点提取频率轨迹，三种方法都失败了：STFT 谱峰追踪被合并瞬间的合拢效应抹平、局部窄窗追踪出现非单调跳变、匹配滤波因归一化 bug 无功而返。根本原因是单探测器在旋进早期 SNR 只有数倍——必须用探测器网络相干分析才能"看见"轨迹。所以最终选择用 PN 解析式重建，并逐项验证参数（如 GW150914 的 251 Hz 与 Abbott et al. 2016 一致）。

详见 `videos/` 对应的 README 与对话记录。

## License

MIT
