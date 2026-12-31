---
title: 下行通信
description: BS→UE 的信道估计、CFO/SFO 跟踪、均衡、软解映射与 LDPC 解码。
---

下行处理从 UE 已利用下行同步字段完成[初始同步](/zh-cn/docs/signal-processing/initial-synchronization/)，并取得第 $\gamma$ 帧的 FFT 网格 $\boldsymbol Y_\gamma^\mathrm{DL}$ 开始。完整链路依次为

$$
\text{ZC 信道估计}
\rightarrow
\text{导频相位跟踪}
\rightarrow
\text{逐符号信道重建}
\rightarrow
\text{均衡}
\rightarrow
\text{载荷 LLR}
\rightarrow
\text{LDPC 解码}.
$$

TDD 只处理 $m\in\mathcal S_\mathrm{DL}$ 的资源，FDD 则处理独立下行载波上的完整帧。

## 频域接收模型

在循环前缀覆盖信道时延扩展、单符号内多普勒足够小的条件下，

$$
Y_{n,m,\gamma}^\mathrm{DL}
=b_{n,m,\gamma}^\mathrm{DL}
H_{n,m,\gamma}^\mathrm{DL}
+Z_{n,m,\gamma}^\mathrm{DL},
$$

其中 $t_{m,\gamma}=(m+\gamma M)T_O$，且

$$
H_{n,m,\gamma}^\mathrm{DL}
=\sum_{l=1}^{L_\mathrm{DL}}
\alpha_l^\mathrm{DL}(t_{m,\gamma})
e^{j2\pi\left[
(f_{D,l}^\mathrm{DL}+\Delta\bar f_{c,\gamma}^\mathrm{DL})
(t_{m,\gamma})
-\kappa_n\Delta f
(\tau_{l,\mathrm{prop}}(t_{m,\gamma})
+\tau_\mathrm{DL}^\mathrm{RF}
-\tau_d^\mathrm{UE}(t_{m,\gamma}))
\right]}.
$$

$\Delta\bar f_{c,\gamma}^\mathrm{DL}$ 表示当前帧补偿后仍残留的频偏；$\tau_d^\mathrm{UE}(t)$ 是 UE 当前解调窗口相对于下行发射端帧边界的时变偏移。真实传播时延、下行 RF 群时延与 TO 的定义见[信号模型](/zh-cn/docs/signal-processing/signal-model/#双向通信的时延组成)。

## 信道参考、残余 CFO/SFO 与帧内重建

全带宽 ZC 给出初始 LS 估计

$$
\hat H_{n,m_\mathrm{sync},\gamma}^\mathrm{LS}
=\frac{Y_{n,m_\mathrm{sync},\gamma}^\mathrm{DL}}
{z_n^\mathrm{DL}}.
$$

该估计在时延域限制到循环前缀支撑区并进行 Wiener 平滑后，得到噪声更低的信道锚点。主峰相对 $N_\mathrm{lag}$ 的位置还用于更新下行整数定时；通信仅在累计漂移接近阈值时移动帧起点。

在相邻且都含有相同已知导频的下行符号上，定义

$$
\bar R_\gamma^\mathrm{DL}[n]
=\frac{1}{|\mathcal A_\mathrm{DL}|}
\sum_{m\in\mathcal A_\mathrm{DL}}
(Y_{n,m,\gamma}^\mathrm{DL})^*
Y_{n,m+1,\gamma}^\mathrm{DL},
\qquad n\in\mathcal P,
$$

其中 $\mathcal A_\mathrm{DL}$ 只包含两个符号都属于下行有效区的索引。相位解缠后满足

$$
\varphi_\gamma^\mathrm{DL}[n]
=\arg\bar R_\gamma^\mathrm{DL}[n]
\approx2\pi\left(
f_{o,\gamma}^\mathrm{DL}T_O
-\kappa_n\Delta fN_s\Delta T_{s,\gamma}^\mathrm{DL}
\right).
$$

以 $|\bar R_\gamma^\mathrm{DL}[n]|^2$ 为权重拟合截距 $a$ 和子载波斜率 $b$：

$$
(\hat a,\hat b)
=\arg\min_{a,b}\sum_{n\in\mathcal P}
|\bar R_\gamma^\mathrm{DL}[n]|^2
\left|
\operatorname{unwrap}(\varphi_\gamma^\mathrm{DL}[n])-a-b\kappa_n
\right|^2,
$$

$$
\hat f_{o,\gamma}^\mathrm{DL}
=\frac{\hat a}{2\pi T_O},
\qquad
\Delta\hat T_{s,\gamma}^\mathrm{DL}
=-\frac{\hat b}{2\pi\Delta fN_s}.
$$

公共相位项估计残余 CFO 与主导路径多普勒的合成频移，子载波斜率随符号的变化估计 SFO。二者共同用于补偿下行信道的帧内相位演化。

若帧中还包含全带宽信道参考符号，则每个参考位置都可形成锚点 $\hat H_{n,m_a,\gamma}$。位于相邻锚点 $m_a<m<m_b$ 之间的基准信道可按

$$
\hat H_{n,m,\gamma}^{\mathrm{base}}
=(1-\xi_m)\hat H_{n,m_a,\gamma}
+\xi_m\hat H_{n,m_b,\gamma},
\qquad
\xi_m=\frac{m-m_a}{m_b-m_a}
$$

插值。随后叠加由导频估计得到的残余 CFO/SFO 相位，使每个数据符号都使用与其时刻对应的 $\hat H_{n,m,\gamma}^\mathrm{DL}$。没有额外锚点时，从同步符号向第 $m$ 个符号传播：

$$
\hat H_{n,m,\gamma}^\mathrm{DL}
=\hat H_{n,m_\mathrm{sync},\gamma}^\mathrm{DL}
e^{j2\pi(m-m_\mathrm{sync})
(\hat f_{o,\gamma}^\mathrm{DL}T_O
-\kappa_n\Delta fN_s\Delta\hat T_{s,\gamma}^\mathrm{DL})}.
$$

上述残余估计和补偿形式也用于上行，但两条链路各自使用自己的参考资源和观测值。

## ZF 与 MMSE 均衡

零迫（ZF）均衡系数为

$$
G_{n,m}^{\mathrm{ZF}}
=\frac{(\hat H_{n,m}^\mathrm{DL})^*}
{\max(|\hat H_{n,m}^\mathrm{DL}|^2,\epsilon)},
$$

正则化 MMSE 系数为

$$
G_{n,m}^{\mathrm{MMSE}}
=\frac{(\hat H_{n,m}^\mathrm{DL})^*}
{|\hat H_{n,m}^\mathrm{DL}|^2+\hat\sigma_Z^2/E_s}.
$$

ZF 直接反演估计信道，但会在深衰落处放大噪声；MMSE 通过正则化抑制这种噪声增强。数据资源上的均衡符号统一写为

$$
\hat d_{n,m,\gamma}^\mathrm{DL}
=G_{n,m}Y_{n,m,\gamma}^\mathrm{DL},
\qquad(n,m)\in\Omega_\mathrm{data}^\mathrm{DL}.
$$

均衡后的导频误差给出等效噪声方差

$$
\hat\sigma_\mathrm{eq}^2
=\frac{1}{|\Omega_\mathrm{ref}^\mathrm{DL}|}
\sum_{(n,m)\in\Omega_\mathrm{ref}^\mathrm{DL}}
|\hat p_{n,m}^\mathrm{DL}-p_{n,m}^\mathrm{DL}|^2.
$$

## 软信息与 LDPC

`modulation.scheme` 选择 BPSK、QPSK、8PSK、16QAM、32QAM 或 64QAM，默认 QPSK。包标记与包头始终采用 QPSK；接收端先解析包头，再对相应载荷执行所选星座的软解调。星座的平均符号能量归一化为 1，32QAM 使用 8×4 矩形 Gray 星座。

如需使用 NR 基图 2（BG2）传输上下行载荷，在 BS 和 UE 的 YAML 中分别设置以下字段，保留同级的其他参数，重启两端后生效。

```yaml
modulation:
  scheme: QPSK
ldpc:
  code_mode: nr_bg2
  code_rate: "1/2"
  outer_code: none
```

该模式采用提升因子 64，每块承载 64 字节。末块不足 64 字节时补零。码率匹配和比特交织后，每块的 1,024 个编码比特映射到 512 个 QPSK 载荷符号。接收端按包头中的长度恢复原始数据。

上下行均可使用 `ldpc.code_mode: long`。每个长 LDPC 码字有 16,200 位，`ldpc.long_info_bits` 可取 13,320 或 14,400。最后一个码字省略已知零信息位，保留全部校验位，所以净码率随包长变化。短包的每包校验开销较高。

可选载荷外码先追加 CRC-24/OPENPGP，再编缩短 BCH。每段最多 2,000 字节，`bch2_crc24` 每段增加 7 字节，`bch4_crc24` 增加 10 字节。接收端先译 LDPC，再纠正 BCH，最后核验 CRC。任一段失败就丢弃整个数据包。1,316 字节短码包原有 7 字节填充，恰好容纳 `bch2_crc24`。

短码模式下，`ldpc.code_rate` 选择载荷码率，可设为 `1/2`（默认）、`2/3` 或 `3/4`。BS 与 UE 必须设置相同值，保存后重启两端后端。该配置同时用于上下行，可与任一种载荷调制方式组合。包标记、BCH mini-header 和帧标识继续使用现有 QPSK 格式。

| 载荷码率 | 每块信息位数 | 每块实际发送的编码位数 |
| --- | ---: | ---: |
| `1/2` | 504 | 1008 |
| `2/3` | 504 | 756 |
| `3/4` | 504 | 672 |

这些传输码率由现有 LDPC(1008,504) 母码进行码率匹配得到。`2/3` 和 `3/4` 分别删余 252 和 336 位。较高码率占用的载荷符号更少，但纠错余量也更小；每个信息块仍使用母码译码器，计算量不会随发送位数同比下降。表中码率不包含控制信息开销、数据包补齐和星座符号补位。

每个经过码率匹配的码块独立映射到完整载荷符号；末尾补位在软解调后丢弃。接收端在删余位置填入零 LLR，再执行 LDPC 译码。

对每个均衡符号 $\hat d$，第 $i$ 个比特的 max-log LLR 为

$$
L_i(\hat d)
\approx
\frac{
\min\limits_{a\in\mathcal A_i^{(1)}}|\hat d-a|^2
-\min\limits_{a\in\mathcal A_i^{(0)}}|\hat d-a|^2
}{\hat\sigma_\mathrm{eq}^2},
$$

其中 $\mathcal A_i^{(b)}$ 是第 $i$ 位标记为 $b$ 的所选星座子集。保留 LLR 幅度比先做硬判决能向 LDPC 解码器提供可靠度信息。

发送端的逻辑顺序为

$$
\text{信息比特}
\rightarrow\text{LDPC 编码}
\rightarrow\text{加扰}
\rightarrow\text{交织}
\rightarrow\text{码率匹配}
\rightarrow\text{星座映射},
$$

UE 在软解调后先恢复母码 LLR，再执行软解交织、软解扰和 LDPC 解码，最终恢复下行信息比特。与此同时，$\hat H_{n,m,\gamma}^\mathrm{DL}$ 与均衡判决还会继续供[双站感知](/zh-cn/docs/signal-processing/bistatic-sensing/)使用。

### CPU LDPC 译码参数与吞吐基准

在 `BS.yaml`（上行接收）或 `UE.yaml`（下行接收）的 `ldpc` 分组中可独立调节 CPU 译码参数，发送端码矩阵与帧结构保持不变（也可在 [OpenISAC Studio](/zh-cn/docs/tools-workflows/web-config-console/) 的 **LDPC 译码** 模块编辑并保存）：

```yaml
ldpc:
  decoder_iterations: 12
  nms_normalization_factor: 0.75
  fixed_point: false
```

- `decoder_iterations`：最大迭代次数，正整数，默认 `12`。syndrome 提前结束始终开启，实际迭代次数可能少于上限；增大上限通常改善弱信号纠错，但增加弱信号下的译码负载。
- `nms_normalization_factor`：NMS 归一化系数，有限值且位于 `(0, 1]`，默认 `0.75`。Q16 定点模式支持 `0.125` 步进（`0.125`、`0.25`、`0.375`、`0.5`、`0.625`、`0.75`、`0.875`、`1.0`）。建议结合 BER/FER 或完整载荷校验评估取值。
- `fixed_point`：设为 `true` 启用 int16/Q16 分层 NMS 译码路径，通过 `fixed_point_scale` 设置 int16 饱和前的 LLR 缩放因子（默认 `16`，建议取 2 的幂）。

修改并保存 YAML 后需重启对应 BS 或 UE 生效；Studio 保存和后端 YAML 加载都会检查迭代次数与 NMS 归一化系数的取值范围并对非法取值报错。

如需在目标主机上评估迭代次数、NMS 系数与定点模式的单核吞吐，可从仓库根目录编译 `LDPCFixedBench` 并在 `build/` 中运行（示例绑定空闲核心对比 6 次迭代 / 1.0 系数与默认 12 次迭代 / 0.75 系数）：

```bash
cmake --build build --target LDPCFixedBench -j4
cd build
taskset -c 5 ./LDPCFixedBench 32768 32 4 6 1.0 2 7
taskset -c 5 ./LDPCFixedBench 32768 32 4 12 0.75 2 7
```

绑定 CPU 编号需按本机拓扑调整，避免与运行中的实时线程共享物理核心。可选位置参数依次为 `frames`、`q16_scale`、`q8_scale`、`iterations`、`nms`、`timing_esn0_db` 和 `reps`，默认值为 `8192 64 4 12 0.75 2 5`。`frames` 须为 64 的正整数倍；将 `timing_esn0_db` 从 `2` 改为 `-0.5` 可对比弱信号负载。基准程序不会修改任何运行时 YAML。

基准测试采用固定随机种子、BPSK AWGN 信道及相同的 `(1008, 504)` 校验矩阵对比 float32 与 Q16 NMS：先独立统计 BER/FER，再在开启 syndrome 提前结束的条件下报告多次译码的中位信息位吞吐（Mbps）。其中 $E_s/N_0$ 按单个编码 BPSK 比特能量定义，对应 1/2 码率下 $E_b/N_0$ 高 `3.01 dB`，编码位吞吐为信息位吞吐的两倍。Q16 输出的 `dec+quant_Mbps` 是将独立计时的量化与译码串行相加的估算值，并非接收机端到端实测；Q8 路径采用 MS 而非 NMS 系数。测试结果仅反映单核译码核心性能，不包含 OFDM 处理、SDR 收发与 UDP 有效吞吐。
