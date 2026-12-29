---
title: 多通道单站感知
description: BS 侧多通道去调制、杂波抑制、距离–多普勒–角度与微多普勒处理。
---

BS 以已知下行 OFDM 波形照射场景，并在 $R$ 个同步感知通道上接收回波。多通道处理保留同一目标在阵列上的复相位关系，因此结果不仅包含距离和多普勒，还可以在 ULA 假设下估计到达角。

查看单站界面的截图、按钮功能和实验流程，请参阅[感知界面操作指南](/zh-cn/docs/tools-workflows/sensing-viewers/)。

## 1. 多通道时频栅格

定义第 $(n,m,\gamma)$ 个资源上的接收向量

$$
\boldsymbol Y_{n,m,\gamma}^\mathrm{sens}
=
\begin{bmatrix}
Y_{n,m,\gamma}^{(0)}&\cdots&Y_{n,m,\gamma}^{(R-1)}
\end{bmatrix}^{T}.
$$

在最大回波时延不超过循环前缀、单符号内多普勒远小于 $\Delta f$ 时，

$$
\boldsymbol Y_{n,m,\gamma}^\mathrm{sens}
=b_{n,m,\gamma}^\mathrm{DL}
\sum_{p=1}^{P+C}
\beta_p\boldsymbol a(\theta_p)
e^{j2\pi\left(f_{D,s,p}t_{m,\gamma}
-\kappa_n\Delta f\tau_{s,p}^\mathrm{link}\right)}
+\boldsymbol Z_{n,m,\gamma},
$$

其中 $t_{m,\gamma}=(\gamma M+m)T_O$，$\tau_{s,p}^\mathrm{link}=\tau_{s,p}^\mathrm{prop}+\tau_\mathrm{sens}^\mathrm{RF}$。由于 $b_{n,m,\gamma}^\mathrm{DL}$ 已知，可以逐元素去除调制：

$$
\boldsymbol F_{n,m,\gamma}
=\frac{\boldsymbol Y_{n,m,\gamma}^\mathrm{sens}}
{b_{n,m,\gamma}^\mathrm{DL}}
=\sum_{p=1}^{P+C}
\beta_p\boldsymbol a(\theta_p)
e^{j2\pi\left(f_{D,s,p}t_{m,\gamma}
-\kappa_n\Delta f\tau_{s,p}^\mathrm{link}\right)}
+\tilde{\boldsymbol Z}_{n,m,\gamma}.
$$

将所有通道保留下来可形成三阶信道张量，其中 $M_\mathrm{sens}$ 是每帧感知符号数：

$$
\mathcal F_\gamma
\in\mathbb C^{N\times M_\mathrm{sens}\times R}.
$$

## 2. 阵列通道校准

真实多通道观测通常还包含各通道固定的复增益。令

$$
\boldsymbol C=\operatorname{diag}(g_0,g_1,\ldots,g_{R-1})
$$

表示相对于参考通道的幅相响应，则校准后的信道向量为

$$
\boldsymbol F_{n,m,\gamma}^{\mathrm{cal}}
=\boldsymbol C^{-1}\boldsymbol F_{n,m,\gamma}.
$$

后续距离和多普勒处理可以逐通道进行，但角度估计必须使用校准后的跨通道相位。公共复增益只改变整体幅度与相位，不改变角度；通道间的相对相位偏差则会直接形成角度偏差。

## 3. 慢时间序列与杂波抑制

从连续帧中选取等间隔感知符号，并用慢时间索引 $q$ 表示：

$$
\boldsymbol F[n,q]
=\boldsymbol F_{n,m_q,\gamma_q}^{\mathrm{cal}},
\qquad
t_q=qT_\mathrm{slow}.
$$

若每隔 $M_D$ 个 OFDM 符号取一次，则 $T_\mathrm{slow}=M_DT_O$。TDD 中只选择下行有效资源；用于普通 Doppler FFT 的样本应保持等间隔，否则应使用实际 $t_q$ 进行非均匀谱估计。

静态与近静态反射集中在零多普勒附近。对每个子载波和阵列通道沿 $q$ 方向施加高通 MTI：

$$
\tilde{\boldsymbol F}[n,q]
=\frac{1}{a_0}
\left(
\sum_{i=0}^{I}b_i\boldsymbol F[n,q-i]
-\sum_{j=1}^{J}a_j\tilde{\boldsymbol F}[n,q-j]
\right).
$$

$\{b_i\}$ 与 $\{a_j\}$ 分别是前向和反馈系数。该滤波在零多普勒附近形成阻带，抑制固定泄漏和静态杂波，同时保留阻带外的运动目标。若目标本身接近零速度，则应缩窄阻带或直接使用未做 MTI 的信道张量。

## 4. 距离–多普勒处理

将连续慢时间流分成长度为 $M_s$ 的相干处理区间。令 $N_\mathrm{Per}$ 和 $M_\mathrm{Per}$ 分别为时延 IFFT 与 Doppler FFT 的长度。对二维窗 $w[n,q]$，每个距离–多普勒单元的阵列复向量为

$$
\boldsymbol z_\gamma[k_\tau,k_f]
=\sum_{q=0}^{M_s-1}\sum_{n=0}^{N-1}
\tilde{\boldsymbol F}_\gamma[n,q]w[n,q]
e^{j2\pi\kappa_n k_\tau/N_\mathrm{Per}}
e^{-j2\pi qk_f/M_\mathrm{Per}}.
$$

不区分角度时，可使用非相干阵列功率

$$
P_\mathrm{RD}[k_\tau,k_f]
=\frac{1}{NM_s}
\left\|\boldsymbol z_\gamma[k_\tau,k_f]\right\|_2^2.
$$

经 FFT 移位后的 Doppler 索引按有符号 $k_f$ 解释：

$$
\hat\tau^\mathrm{link}=\frac{\hat k_\tau}{N_\mathrm{Per}\Delta f},
\qquad
\hat f_D=\frac{\hat k_f}{M_\mathrm{Per}T_\mathrm{slow}},
$$

$$
\hat\tau^\mathrm{prop}
=\hat\tau^\mathrm{link}-\tau_\mathrm{sens}^\mathrm{RF},
\qquad
\hat r=\frac{c\hat\tau^\mathrm{prop}}{2},
\qquad
\hat v=\frac{c\hat f_D}{2f_c}.
$$

零填充增加显示采样密度，但基本距离分辨率仍由 $B$ 决定，多普勒分辨率仍由相干观测时长 $M_sT_\mathrm{slow}$ 决定。

## 分辨率与无模糊范围

使用连续带宽 $B=N\Delta f$ 时，基本时延分辨率为 $\Delta\tau=1/B$，对应单站距离分辨率

$$
\Delta r_\mathrm{mono}=\frac{c}{2B}.
$$

等间隔子载波形成的循环时延无模糊周期为 $1/\Delta f$，对应单站距离周期 $c/(2\Delta f)$；实际无符号间干扰的回波时延仍应落在循环前缀 $T_\mathrm{CP}$ 内。慢时间采样间隔为 $T_\mathrm{slow}$、相干处理长度为 $M_s$ 时，多普勒分辨率和两侧无模糊范围分别为

$$
\Delta f_D=\frac{1}{M_sT_\mathrm{slow}},
\qquad
|f_D|<\frac{1}{2T_\mathrm{slow}}.
$$

对应速度分辨率为 $c\Delta f_D/(2f_c)$。零填充只增加显示采样密度，不改变这些基本分辨率或无模糊范围。

## 5. ULA 角度处理

对固定的 $(k_\tau,k_f)$ 单元，用 ULA 导向矢量扫描角度：

$$
P_\mathrm{RDA}[k_\tau,k_f,\theta]
=\frac{
\left|\boldsymbol a^H(\theta)
\boldsymbol z_\gamma[k_\tau,k_f]\right|^2
}{R^2NM_s}.
$$

其峰值给出

$$
\hat\theta
=\arg\max_{\theta}P_\mathrm{RDA}[k_\tau,k_f,\theta].
$$

对单个主导目标，校准后的阵列相位近似满足

$$
\angle z_r\approx\phi_0+r\mu,
\qquad
\mu=\frac{2\pi d_a}{\lambda}\sin\theta.
$$

因此也可先对通道相位解缠并拟合斜率 $\hat\mu$，再计算

$$
\hat\theta
=\arcsin\!\left(\frac{\lambda\hat\mu}{2\pi d_a}\right).
$$

$d_a\le\lambda/2$ 可避免可见角域内的空间混叠。多个目标落入同一距离–多普勒单元时，简单相位斜率不再对应单一角度，应改用波束扫描、空间 FFT 或更高分辨率的阵列估计方法。

## 6. 多通道微多普勒

先对频率轴做 IFFT，得到各通道的距离–慢时间序列

$$
\boldsymbol r[k_\tau,q]
=\frac{1}{N}\sum_{n=0}^{N-1}
\tilde{\boldsymbol F}[n,q]e^{j2\pi nk_\tau/N}.
$$

选择目标距离单元 $k_\tau^\star$ 后，可以直接对各通道功率合成，也可以先对关注角度 $\theta_0$ 波束形成：

$$
r_{\theta_0}[q]
=\frac{1}{R}\boldsymbol a^H(\theta_0)
\boldsymbol r[k_\tau^\star,q].
$$

长度为 $M_w$、步长为 $M_H$ 的短时傅里叶变换为

$$
G[u,k_f]
=\sum_{\ell=0}^{M_w-1}
r_{\theta_0}[uM_H+\ell]
w_\mathrm{md}[\ell]
e^{-j2\pi k_f\ell/M_\mathrm{md}}.
$$

$|G[u,k_f]|^2$ 描述目标细微运动随时间的 Doppler 展开；先做角度波束形成可以抑制同一距离单元内来自其他方向的干扰。

## 7. 独立微多普勒采集与多点 IQ 录制

在单站查看器选择显示通道，展开 **Micro-Doppler**，在 **Mode** 中选择 **rolling** 或 **burst**。在 **Connection → Capture connection** 中设置采集主机和起始端口。主机留空时跟随主连接。默认仅监听本机，通道 $k$ 使用端口 $19640+2k$ 和下一端口。远程查看时可通过 SSH 转发这两个 TCP 端口。独立微多普勒（DD）和 IQ 录制默认都关闭。在网页配置的 **IQ Recording** 中勾选录制点，或把以下配置合并到 `BS.yaml`。运行中在查看器的 **IQ Recorder** 中调整参数。点击 **Trigger IQ recording**，同时录制 500 ms 的 RD 接收符号和 DD 滤波前后的距离门。

```yaml
sensing:
  output_mode: dense
  capture_bind: 127.0.0.1
  capture_port: 19640
  dd:
    enabled: true
    mode: rolling
    accelerator: auto
    frontend_output: range_gate
    range_gate: {bin: 8, bin_count: 3}
    mti: {enabled: true, domain: range_gate, cutoff_hz: 30}
    burst: {symbol_stride: 2, capture_duration_ms: 500, period_ms: 2000, trigger: auto}
    rolling: {symbol_stride: 4, history_duration_ms: 3000, refresh_interval_ms: 50}

iq_recording:
  enabled: true
  mode: triggered
  duration_ms: 500
  rd_rx: true
  dd_gate: true
  dd_mti: true
```

DD 使用独立的符号步长。默认 `burst` 模式每 2 秒采集 500 ms，整幅谱完成后刷新一次。`single` 采集一次，`external` 等待 **Trigger burst** 或控制命令。`rolling` 持续更新最近 3 秒。两种模式的 `stft` 子项按 `window_length`、`hop_length`、`fft_size` 排列，默认分别为 256、8、1024 和 128、8、512。MTI 默认作用于距离门复数 IQ，也可选 `csi`。

`sensing.dd.range_window` 指定距离变换前的子载波窗，`sensing.dd.stft_window` 指定每个 STFT 段的慢时间窗。两项默认均为 `hamming`，也可设为 `hann`、`blackman` 或 `rectangular`（关闭加窗）。处理器按两个窗的系数和补偿相干增益。

`sensing.dd.track_strongest` 和 `sensing.dd.cancel_center` 默认关闭。启用追踪时，保持查看器连接并显示对应通道。查看器将 RD 峰值时延换算为微多普勒距离门，断开后基站保持最后的参考值。滚动模式连续换门时保留已有谱列，新距离门积累满一个窗后继续追加，不插入空列。时间轴按已显示的谱列和步长计算。突发模式在下一次采集时换门。

启用中心多普勒补偿时，保持查看器连接并让目标位于 RD 可见范围内。固定门使用该时延的最强峰，开启追踪后使用目标峰。MTI 先在原始频率下抑制近零频杂波，再对每个 STFT 窗做反向频移。补偿保留主峰幅度，距离门 IQ 录制保留频移前的信号。

在 **BS compute** 中选择计算设备。默认的 `accelerator: auto` 在支持 GPU 的 BS 上优先使用 GPU 加速 DD 的 FFT 和信道估计，初始化失败时回退到 CPU。可设为 `cpu`，或在 GPU 版 BS 上设为 `gpu`。启用系统响应校准时，DD 使用该通道的校准结果。

当 `sensing.backend_processing_enabled: false` 时，通过 **Frontend input** 选择送往 Python 或外部处理器的数据。

- `frontend_output: range_gate` 默认只传所选距离门的复数 IQ。距离门 MTI 由前端执行。选择 CSI 域 MTI 时，BS 先滤波再选门，消息头中 `gate_filtered` 为真，前端直接做短时傅里叶变换。
- `frontend_output: csi` 发送 MTI 前的完整 CSI。前端自行做距离变换、选门、MTI 和短时傅里叶变换。

在 50 MS/s、1024 点 FFT、128 点 CP、DD 步长 2 下，每个慢时间样本间隔 46.08 μs。按每个复数 8 字节计算，完整 CSI 的连续载荷约为 177.8 MB/s，选 3 个距离门时约为 0.52 MB/s。后端模式由 BS 直接输出谱图。

启用 MTI 后，滤波器在两次 Burst 之间和等待触发时持续运行。每次 Burst 单独进行 STFT 分窗。首次出谱需要等待滤波预热和一次完整采集。后续自动采集按设定周期启动，周期短于采集时长时连续采集。调整 STFT 点数、窗长、步长或 Burst 时间设置会保留滤波状态。

由前端执行 MTI 时，等待期间仍会传输 IQ，前端只用这些样本更新滤波状态。中途打开查看器或网络丢失 IQ 时，前端先在本地预热，再显示下一幅完整的谱图。选择距离门 IQ 可减少网络流量。

Rolling 连续换门时，重叠的距离单元保留滤波状态，新增距离单元需要预热。改变采样步长、滤波参数或遇到时间中断时，重新建立滤波状态。查看器保留上一幅图，直到新谱图可用。

| RD | DD | 数据 |
| --- | --- | --- |
| `rd_rx` | `dd_rx` | 去掉 CP 的接收符号 |
| — | `dd_tx` | IFFT 前的频域发射参考 |
| `rd_csi` | `dd_csi` | MTI 前的信道估计 |
| `rd_range` | `dd_range` | 距离变换结果，DD 保存滤波前数据 |
| `rd_mti` | `dd_mti` | MTI 后的 RD 信道估计或 DD 距离门复数 IQ。**Range gate IQ after MTI** 记录所选全部距离单元，位于多普勒补偿和 STFT 之前，需开启微多普勒采集和 MTI |
| `rd_map` | `dd_gate` | RD 复数矩阵或 DD 滤波前距离门 |

选择 **Micro-Doppler → RX after CP removal (every symbol)** 可用 `dd_rx` 录制窗口内每个去 CP 后的接收符号，步长固定为 1。关闭微多普勒采集、改变步长、Burst 间隔和 MTI 预热均不影响此录制点。`rd_rx` 使用 RD 步长。除 `dd_tx` 外，其余 DD 录制点跟随微多普勒采集，其中 `dd_csi`、`dd_range`、`dd_gate` 保留预热阶段的数据，`dd_mti` 从预热结束后开始保存。

选择 **Micro-Doppler → TX Reference (frequency domain, every symbol)** 或设置 `iq_recording.dd_tx: true`（默认关闭）。每行包含一个符号的 `fft_size` 个 complex64 频点，直流在第 0 列，步长为 1，覆盖 Burst 间隔。可单独录制，也可同时选择 `dd_rx`，两路按相同符号分段。按 `first_symbol` 对齐后，在发射值非零的频点上用接收行的 FFT 除以发射行，得到校准前的信道估计。两路同时录制时，原始 IQ 数据量翻倍。

在 Linux 上，`dd_rx` 和 `dd_tx` 的单次和触发录制优先缓存在内存中，缓存达到上限或录制结束后由独立线程写盘。每通道缓冲上限为 4 GiB 和启动录制线程时空闲内存的四分之一按通道均分后的较小值。状态为 **Writing** 时仍在写盘，等到 **Complete** 后再复制文件。检查 **Drops** 和各段 YAML 中的 `gap_symbols`，按实际符号位置拼接。

`continuous` 连续录制，`single` 启用时录制一次，`triggered` 等待手动触发，`periodic` 每隔 `period_ms`（默认 2000 ms）录制一次。后三种使用 `duration_ms`。仅运行中的处理步骤会产生数据。录制 DD 处理结果时，采集与 IQ 录制窗口应重叠。录制 RD 距离像或矩阵时需在 BS 执行对应变换。

在 **IQ Recorder → Recording channels** 选择同一 BS 上的录制通道。CH1 对应逻辑通道 0，CH2 对应逻辑通道 1。选择录制点，统一模式、时长和周期并启用录制。仅需手动触发时选择 `triggered`，单路点击 **Trigger IQ recording**，多路点击 **Trigger selected channels together**。微多普勒处理结果依赖各路自己的采集设置。

在 **Synchronized IQ trigger** 中指定 **Start symbol**，留空时 BS 从组内最新帧向后至少 50 ms 和两帧，向上对齐到帧边界。也可输入大于所有通道当前符号、且为每帧符号数整数倍的绝对符号索引。点击 **Start IQ group**，从各路 **Start** 读数核对共同起点。

分组启动会结束所选通道原有的录制窗口，在预约起点重新开始，等待期间会有空档。自动化程序向组内任一通道的控制端口发送一次 `{"action":"start_iq_group","channels":[0,1,2,3]}`，可加 `"symbol":102000` 指定起点。检查回复中的 `iq_trigger_symbol` 或 `rejected`。各文件的 `trigger_symbol` 表示共同窗口起点，`first_symbol` 表示该节点在窗口内的首个有效采样或完整图的起点。步长、Burst 空档和丢帧会影响首个有效采样，跨节点配对时使用 `first_symbol` 和 `stride`。

文件保存在 BS 工作目录的 `capture/`。每个点按通道分别写入行优先的 `.c64`。用 NumPy 的 `complex64` 读取并按同名 `.c64.yaml` 中的 `width` 分行。参数或时间轴变化会分段，结合 `first_symbol`、`stride` 和 `gap_symbols` 对齐。整幅 RD 矩阵按首符号归属录制窗口。
