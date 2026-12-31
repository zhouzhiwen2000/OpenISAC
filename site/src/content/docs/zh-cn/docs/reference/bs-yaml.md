---
title: BS YAML 参考
description: BS 运行配置参数、取值和作用说明。
---

## 使用说明

`BS` 从启动时的当前工作目录读取 `BS.yaml`。建议先复制与硬件和场景匹配的 `config/BS_*.yaml` 模板，再在副本上修改。配置不会在运行中自动重载；修改后需要重启 BS。

下表按 YAML 顶层结构排列，并使用 `uplink.arq_enabled` 这样的完整路径区分同名字段。“典型值”用于说明常见配置，不代表所有模板的默认值。可选配置节省略时，程序使用解析器默认值。

> 帧结构、上下行双工、频率和资源映射等联动参数必须与 UE 配置一致。

## 参数表

### `radio`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `radio.radio_backend` | `string` | `uhd` | 真实 USRP 选 `uhd`，OmniCore SDR USB 选 `omnisdr`，共享内存仿真器选 `sim`。 |
| `radio.timed_burst` | `bool` | `false` | 在 UHD 上启用定时 TDD 突发发送。需要 `uplink.enabled: true` 和 `uplink.duplex_mode: tdd`。接收保持连续。 |
| `radio.tx_ahead_frames` | `int` / 帧 | `2` | 根据本机接收进度提前 1–32 帧提交发送数据。启动或接收暂停时使用设备时钟。 |
| `radio.tx_advance_samples` | `int` / 采样点 | `0` | 本机发射链路的固定提前量。从 0 到一帧采样点数减 1，可超过循环前缀长度。 |

使用 `BS_X310_Duplex.yaml` 和 `UE_X310_Duplex.yaml` 时，在两端的 `radio` 下设置 `timed_burst: true` 并重启。50 MS/s 下每帧 115200 点，时长 2.304 ms。BS 每帧只发送前 103680 点。保护间隔和上行窗口保持空闲。调整固定提前量后，重新检查单站直达径位置和 `DUTI` 上行接收窗口。

OmniCore SDR 的 USB 驱动安装、通道选择和启动步骤见[配置指南](../../tools-workflows/omnisdr/)。

### `simulation`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `simulation.session` | `string` | `oisac_sim` | BS、UE 和 `ChannelSimulator` 共用的仿真会话名称；三者必须一致。 |
| `simulation.enable_comm_rx` | `bool` | `true` | 仿真器生成 UE 通信接收路径。 |
| `simulation.enable_sensing_rx` | `bool` | `true` | 仿真器生成单站感知 RX 路径。 |
| `simulation.enable_uplink` | `bool` | `false` | 仿真器转发 UE 到 BS 的上行流。 |
| `simulation.pacing_enabled` | `bool` | `true` | 按实时采样速率调节仿真输出节奏。 |
| `simulation.noise_power_dbfs` | `float` / dBFS | `-70` | 每个 RX 通道的 AWGN 功率；很低的值近似关闭噪声。 |
| `simulation.snr_control_enable` | `bool` | `false` | 在加 AWGN 前缩放干净信号，以维持 `target_snr_db`。 |
| `simulation.target_snr_db` | `float` / dB | `40` | 开启 SNR 控制时的目标 SNR。 |
| `simulation.control_port` | `int` | `10002` | ChannelSimulator 运行时 SNR 控制 ZMQ 端口。 |
| `simulation.cfo_hz` | `float` / Hz | `0` | UE 下行 RX 校正前的 BS→UE 初始载波频偏。UE→BS 初始频偏符号相反，FDD 下还会按上下行载频比缩放；之后随 UE 上行 TX retune 动态更新残余 CFO。 |
| `simulation.sample_rate_offset_ppm` | `float` / ppm | `0` | UE 相对 BS 的采样钟偏差。 |
| `simulation.timing_offset_samples` | `int` / samples | `0` | 注入到 RX 的固定整数采样延迟。 |
| `simulation.array_spacing_m` | `float` / m | `0.04283` | ULA 物理阵元间距；`<=0` 时使用 `array_spacing_lambda`。 |
| `simulation.array_spacing_lambda` | `float` / lambda | `0.5` | 旧版按波长归一化的 ULA 间距。 |
| `simulation.ring_capacity_samples` | `int` / samples | `262144` | 每条共享内存数据流的环形缓冲区容量。 |
| `simulation.steering_override_file` | `string` | `""` | 可选的阵列流形矩阵文件；留空时按 `angle_deg` 生成 ULA 阵列流形。配置该文件后，`angle_deg` 不再参与阵列响应计算，角度对应的幅相响应需预先写入矩阵。 |
| `simulation.comm_multipath_taps[]` | `object[]` | 可选 | 通信抽头延迟线的静态多径抽头，字段为 `delay_samples`、`gain_db`、`phase_deg`。 |
| `simulation.targets[]` | `object[]` | 可选 | 单站感知点目标，字段为 `range_m`、`velocity_mps`、`gain_db`、`angle_deg`。 |
| `simulation.bistatic_targets[]` | `object[]` | 可选 | 双站/通信点目标，字段同上。 |

### `modulation`

| 路径 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `modulation.scheme` | `string` | `QPSK` | 业务载荷调制方式：`BPSK`、`QPSK`、`8PSK`、`16QAM`、`32QAM` 或 `64QAM`。同时用于上下行，BS 与 UE 必须一致，重启后生效。 |

在两端 YAML 中添加或修改：

```yaml
modulation:
  scheme: 16QAM
```

也可在 `config_web_editor` 的 BS、UE 页面中选择 **Payload modulation** / `scheme` 并保存。两端停止后修改配置，再使用原启动脚本重新启动。省略该配置时使用 QPSK。

所有载荷星座均采用 Gray 编码，并归一化到单位平均符号能量。32QAM 为 **8×4 矩形星座**。同步序列和导频保持原设计，包标记、包头及帧标识仍使用 QPSK。调制方式由两端配置约定，不进行自动协商。

每个载荷符号分别承载 1、2、3、4、5、6 个编码比特。较高阶调制需要更好的信噪比、相位稳定性和射频线性度；在相同采样率和资源网格下可提高理论载荷容量，实际 UDP 吞吐还取决于 LDPC 处理能力、帧开销和丢包情况。详见[软解调与 LDPC](/zh-cn/docs/signal-processing/ue-reception/#软信息与-ldpc)。

### `rf_sampling`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `rf_sampling.sample_rate` | `float` / Hz | `50000000` | 基带采样率。 |
| `rf_sampling.bandwidth` | `float` / Hz | `50000000` | 模拟带宽，通常与采样率一致。 |

### `radio_device`

已有配置仍可使用 `usrp_device`。两个配置段中同名的字段以 `radio_device` 的值为准。网页配置编辑器保存时使用 `radio_device`。

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `radio_device.device_args` | `string` | `addr=...` | 所选无线后端共用的设备参数，例如网络地址或 USB 序列号。 |

### `clock_time`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `clock_time.clock_source` | `string` | `external` | 全局时钟源：`internal`、`external` 或 `gpsdo`。 |
| `clock_time.time_source` | `string` | `internal` | 全局时间/PPS 源；空字符串表示跟随 `clock_source`。 |

只要 BS 解析后的 `clock_source` 非空，CPU、CUDA 和 HIP BS 就会在启动的
非实时阶段先观察一次 PPS 跳变，再对 TX USRP 以及所有独立的 sensing/uplink
RX USRP 同时武装 `set_time_next_pps(0)`。单台物理 USRP 使用
`time_source: internal` 时也会执行该路径；`time_source` 只选择 PPS 输入，不再决定
是否执行启动对齐。当解析后的目标包含多台独立 USRP 时，每台都必须使用
`time_source: external` 或 `gpsdo` 以共享同一 PPS 时间基准，否则会在武装任何设备前
拒绝启动。只有全部设备都观察到目标
边沿使 device time 计数器回跳、报告 `time_last_pps=0`，且各设备 `time_now`
处于一致时间轴后才开始开流；PPS 缺失、backend 不支持或验证失败都会中止启动，
不再回退到任意软件时刻的 `set_time_now(0)`。对 `gpsdo`，该操作会有意用零点
替换原有的类 UTC device-time epoch。该步骤消除软件时间原点偏移，但不会消除
X310 PPS 捕获本身的量化（200 MHz master clock 下为 5 ns）。

### `ofdm_frame`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `ofdm_frame.fft_size` | `int` | `1024` | OFDM FFT 点数。 |
| `ofdm_frame.cp_length` | `int` / samples | `128` | 循环前缀长度。 |
| `ofdm_frame.sync_pos` | `int` | `1` | 帧内同步符号索引。 |
| `ofdm_frame.enable_sec_sync_symbol` | `bool` | `false` | 预留 `sync_pos-1` 作为重复 ZC 同步符号。 |
| `ofdm_frame.enable_cfo_training_sequence` | `bool` | `false` | 预留 `sync_pos+1` 作为重复 CFO training field。 |
| `ofdm_frame.cfo_training_period_samples` | `int` / samples | `16` | CFO training field 重复周期，必须整除 `fft_size`。 |
| `ofdm_frame.num_symbols` | `int` | `100` | 每帧 OFDM 符号数。 |
| `ofdm_frame.sensing_symbol_num` | `int` | `100` | 参与感知处理的符号数。 |
| `ofdm_frame.zc_root` | `int` | `29` | 同步/前导 Zadoff-Chu 根。 |
| `ofdm_frame.pilot_positions` | `int[]` | `[571,...]` | 梳状导频子载波索引。 |
| `ofdm_frame.midframe_pilot_symbols` | `int[]` | `[]` | 可选帧内 BPSK 导频符号索引。 |
| `ofdm_frame.midframe_pilot_seed` | `int` | `1296453708` | 确定性帧内 BPSK 导频种子，TX/RX 必须一致。 |

### `cuda`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `cuda.cuda_precision_profile` | `string` | `fp32` | `fp32` 完全保留现有路径；`mixed_fp16` 对批量 OFDM FFT/IFFT 的存储和计算使用 FP16，感知、信道估计、跟踪、均衡及敏感归约仍使用 FP32。不支持的 FP16 FFT 形状会自动回退 FP32。 |
| `cuda.cuda_mod_pipeline_slots` | `int` | `3` | CUDA 调制流水线 slot 数，小于 `1` 会钳制。 |

### `ldpc`

在 BS 和 UE 的 **LDPC** 配置中选择相同的码型和外码，保存并重启两端。以下示例选择长码并开启载荷纠错与检错。

```yaml
ldpc:
  code_mode: long
  long_info_bits: 14400
  outer_code: bch4_crc24
```

省略这些键时使用原有短码并关闭外码。CPU、CUDA 和 ROCm 端点的上下行均支持这些组合，也可相互通信。

码率定义和使用取舍见[码率匹配与译码](/zh-cn/docs/signal-processing/ue-reception/#软信息与-ldpc)。

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `ldpc.code_mode` | `string` | `short` | `short` 为 1,008 位母码，`long` 为 16,200 位母码。 `nr_bg2` 使用 BG2、Zc=64，每块承载 64 字节。两端须使用 QPSK、码率 `1/2` 和 `outer_code: none`。 |
| `ldpc.long_info_bits` | `int` | `14400` | 长码信息位数。可选 `13320` 或 `14400`，前者有更多校验位。 |
| `ldpc.outer_code` | `string` | `none` | `bch2_crc24`、`bch4_crc24` 分别纠正每个外码块内至多 2、4 位错误，再以 CRC-24 复核。检测失败则丢弃整个包。 |
| `ldpc.code_rate` | `string` | `1/2` | 短码码率为 `1/2`、`2/3` 或 `3/4`；两端须一致，修改后重启两端。 |
| `ldpc.decoder_iterations` | `int` | `12` | LDPC 最大迭代次数，必须大于等于 1；保留 syndrome 提前结束。 |
| `ldpc.nms_normalization_factor` | `float` | `0.75` | NMS 归一化系数，有限值且在 `(0, 1]` 内；Q16 模式使用 `0.125` 的整数倍。 |
| `ldpc.fixed_point` | `bool` | `false` | 使用 int16/Q16 layered-NMS CPU 解码器而不是 float32。 `nr_bg2` 模式量化输入软信息，内部按单精度迭代。 |
| `ldpc.fixed_point_scale` | `int` | `16` | 固定点模式下 int16 饱和前的 LLR 缩放。 |

这两项用于 BS 上行的 CPU 译码，float32 和 Q16 共用设置。GPU 使用长码或启用外码时也采用这两项设置。省略时使用 12 次迭代和系数 0.75；YAML 中的显式值优先。可在 [OpenISAC Studio](/zh-cn/docs/tools-workflows/web-config-console/) 的 **LDPC 译码** 中修改，保存后重启后端。Q16 支持 `0.125、0.25、0.375、0.5、0.625、0.75、0.875、1.0`；LLR 比例仅在 `fixed_point: true` 时参与计算。增加迭代次数可能改善纠错，同时增加弱信号时的计算量；单核吞吐基准测试方法见 [CPU LDPC 译码参数与吞吐基准](/zh-cn/docs/signal-processing/ue-reception/#cpu-ldpc-译码参数与吞吐基准)。

### `downlink`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `downlink.center_freq` | `float` / Hz | `2400000000` | BS 下行 RF 中心频率。 |
| `downlink.tx_gain` | `float` / dB | `60` | BS 下行 TX 增益。 |
| `downlink.tx_channel` | `int` | `0` | BS 下行 TX 通道索引。 |
| `downlink.tx_device_args` | `string` | `""` | 下行发送专用的设备参数；留空时使用 `radio_device.device_args`。 |
| `downlink.tx_clock_source` | `string` | `""` | TX 时钟源覆盖。 |
| `downlink.tx_time_source` | `string` | `""` | TX 时间源覆盖。 |
| `downlink.wire_format_tx` | `string` | `sc16` | UHD 发送样本格式，常用 `sc16` 或 `sc8`。 |
| `downlink.tx_circular_buffer_size` | `int` | `32` | 送入 TX 的已调制帧队列容量。 |
| `downlink.data_packet_buffer_size` | `int` | `256` | 已编码数据包缓冲区容量。 |
| `downlink.arq_enabled` | `bool` | `false` | 在 BS 发射端开启下行 ARQ。 |
| `downlink.arq_window_packets` | `int` | `256` | 下行 ARQ 最多允许的未确认数据包数；有效范围为 `1`–`32767`。 |
| `downlink.arq_retransmit_timeout_ms` | `int` / ms | `100` | 下行 ARQ 重传超时。 |
| `downlink.arq_max_retries` | `int` | `5` | 下行最大重传次数；`0` 表示窗口内不限次数。 |

### `uplink`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `uplink.enabled` | `bool` | `false` | UE 到 BS 上行/双工路径总开关。 |
| `uplink.duplex_mode` | `string` | `tdd` | `tdd` 使用上行符号窗口；`fdd` 使用 `uplink.center_freq` 和整帧上行。 |
| `uplink.center_freq` | `float` / Hz | `2500000000` | 仅 FDD 使用的上行载波；TDD 使用下行中心频率。 |
| `uplink.symbol_start` | `int` | `90` | TDD 下上行窗口起始符号。 |
| `uplink.symbol_count` | `int` | `10` | TDD 下上行窗口长度；`0` 关闭 TDD 上行。 |
| `uplink.guard_symbols` | `int` | `1` | TDD 上行窗口内的前置 guard 符号数。 |
| `uplink.bs_dl_ul_timing_diff` | `int` / samples | `50` | BS 上行 RX 窗口相对下行 TX 帧锚点的偏移。 |
| `uplink.bs_fft_advance_samples` | `int` / 采样点 | `0` | 将 BS 上行 FFT 窗口提前到循环前缀内，范围为 `0` 至 `ofdm_frame.cp_length`（含两端）。默认 `0`。BS 保留原相位参考，接收帧边界和 `DUTI` 不变。 |
| `uplink.debug_self_channel` | `bool` | `false` | 从上行接收窗口估计本机发送泄漏信道，用于 `DUTI` 调试。 |
| `uplink.ertm_to_enable` | `bool` | `false` | 开启 eRTM 时偏测量负载和 UE 侧 TO 日志。 |
| `uplink.ertm_report_interval_frames` | `int` / frames | `32` | BS 每隔多少个下行发送帧生成一次 eRTM 报告；每份报告同时刷新 BS PPS anchor。 |
| `uplink.rx_gain` | `float` / dB | `0` | BS 上行 RX 增益。 |
| `uplink.rx_channel` | `int` | `0` | BS 上行 RX 通道索引。 |
| `uplink.rx_antenna` | `string` | `""` | BS 上行 RX 天线接口。UHD 可填写所选通道支持的接口名，如 `RX2` 或 `TX/RX`。OmniCore SDR 使用 `RX`。留空或省略时保留设备当前选择。 |
| `uplink.rx_wire_format` | `string` | `sc16` | BS 上行接收的 UHD 样本格式。 |
| `uplink.rx_device_args` | `string` | `""` | 上行接收专用的 USRP 设备参数。 |
| `uplink.rx_clock_source` | `string` | `""` | 上行 RX 时钟源覆盖。 |
| `uplink.rx_time_source` | `string` | `""` | 上行 RX 时间源覆盖。 |
| `uplink.rx_agc_enable` | `bool` | `false` | 开启 BS 上行硬件 RX AGC。 |
| `uplink.rx_agc_low_threshold_db` | `float` / dB | `14` | 滤波后时延谱主峰低于该阈值时提高增益。 |
| `uplink.rx_agc_high_threshold_db` | `float` / dB | `16` | 主峰高于该阈值时降低增益。 |
| `uplink.rx_agc_max_step_db` | `float` / dB | `1` | 单次上行 RX AGC 最大步进。 |
| `uplink.rx_agc_update_frames` | `int` | `4` | 两次上行 AGC 更新之间最少处理帧数。 |
| `uplink.equalizer_mode` | `string` | `mmse` | BS 上行均衡器反演模式：`zf` 或 `mmse`。 |
| `uplink.channel_tracking_mode` | `string` | `pilot_phase` | 上行每符号梳状导频跟踪模式：`disabled` 或 `pilot_phase`。 |
| `uplink.equalizer_mag_floor` | `float` | `1e-6` | 上行信道反演时 `|H|^2` 下限。 |
| `uplink.channel_tracking_min_pilot_snr` | `float` | `1e-4` | 回退前要求的最小梳状导频残差权重。 |
| `uplink.arq_enabled` | `bool` | `false` | 在 BS 接收端开启上行 ARQ。 |
| `uplink.arq_ordered_delivery` | `bool` | `false` | 缓存上行数据包，再按序输出 UDP。 |
| `uplink.arq_window_packets` | `int` | `256` | 上行 ARQ 接收/重排窗口；有效范围为 `1`–`32767`。 |
| `uplink.arq_feedback_interval_ms` | `int` / ms | `10` | 上行 ARQ ACK 反馈的最小时间间隔。 |

### `sensing`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `sensing.rx_wire_format` | `string` | `sc16` | 默认感知 RX wire format。 |
| `sensing.rx_device_args` | `string` | `""` | 默认感知 RX args。 |
| `sensing.rx_clock_source` | `string` | `""` | 默认感知 RX 时钟源覆盖。 |
| `sensing.rx_time_source` | `string` | `""` | 默认感知 RX 时间源覆盖。 |
| `sensing.joint_rx` | `bool` | `false` | 同一台 UHD 设备的多个感知 RX 端口共用一个接收流。 |
| `sensing.rx_channel_count` | `int` | `1` | 单站感知 RX 通道数；`0` 关闭感知 RX。 |
| `sensing.rx_channels[]` | `object[]` | 见下表 | 每通道感知 RX 设置。 |
| `sensing.range_fft_size` | `int` | `1024` | 距离向 FFT 点数。 |
| `sensing.doppler_fft_size` | `int` | `100` | 多普勒向 FFT 点数。 |
| `sensing.view_range_bins` | `int` | `0` | 后端距离-多普勒视图的距离维宽度；`0` 表示完整距离 FFT。 |
| `sensing.view_doppler_bins` | `int` | `0` | 后端距离-多普勒视图的多普勒维高度；`0` 表示完整多普勒 FFT。 |
| `sensing.output_mode` | `string` | `dense` | `dense` 为基于 STRD 的完整输出；`compact_mask` 只导出选中 RE。 |
| `sensing.on_wire_format` | `string` | `complex_float32` | 感知负载的网络传输格式。 |
| `sensing.backend_processing_enabled` | `bool` | `false` | 在支持时额外输出后端距离-多普勒、CFAR 和微多普勒处理结果。 |
| `sensing.enable_mti` | `bool` | `true` | 启动时启用单站动目标显示（MTI）。设为 `false` 可保留静态回波。 |
| `sensing.mti.mode` | `string` | `tunable` | 主图 MTI。选 `tunable` 在线调节截止频率，选 `custom` 从 YAML 加载固定系数。 |
| `sensing.mti.cutoff_hz` | `float` | `0.0` | `tunable` 的单边截止频率，单位 Hz，步进 0.1。0 保留原有滤波响应。正值须低于慢时间采样率的一半，最高 52428.5 Hz。 |
| `sensing.mti.sos` | `list` | — | `custom` 必填 1 至 8 行稳定的实系数二阶节，每行顺序为 `[b0, b1, b2, a0, a1, a2]`，`a0` 非零。 |
| `sensing.symbol_stride` | `int` | `20` | dense 模式启动时默认 STRD。 |
| `sensing.capture_bind` | `string` | `0.0.0.0` | 单站 dense 采集控制和数据端口的绑定地址。 |
| `sensing.capture_port` | `int` | `19640` | 控制端口基址，每个通道占用两个连续端口。设为 `0` 关闭独立 DD 服务。 |
| `sensing.dd.enabled` | `bool` | `false` | 开启独立微多普勒采集。 |
| `sensing.dd.mode` | `string` | `burst` | `burst` 完成一幅后刷新，`rolling` 持续滚动。 |
| `sensing.dd.accelerator` | `string` | `auto` | 自动选择 DD 计算设备，或指定 `cpu`、`gpu`。 |
| `sensing.dd.frontend_output` | `string` | `range_gate` | 前端模式发送完整 CSI 或 `range_gate` 距离门 IQ。 |
| `sensing.dd.mti.domain` | `string` | `range_gate` | 对距离门 IQ 或 `csi` 滤波，默认启用，截止频率 30 Hz。 |
| `iq_recording.enabled` | `bool` | `false` | 启用所选 RD 和 DD 节点的复数 IQ 录制。 |
| `sensing.frame_decimation` | `int` | `1` | 每 N 个完整感知帧处理并输出 1 帧，范围 `1..1000`；不改变帧内 STRD。上位机 `Frame every N` 可在线设置。 |
| `sensing.paired_frame_queue_size` | `int` | `64` | 每个感知通道的 RX/TX 帧配对队列容量。 |
| `sensing.mask_blocks` | 来自 `resource_preview.mask_blocks` | 可选 | 由 resource preview 生成的运行时感知 mask。 |

### UHD 联合接收

在双接收配置中设置 `sensing.joint_rx: true`。同一台设备的通道应使用相同的设备参数字符串和线缆数据格式，并指定不同的 `usrp_channel`。至少一台设备要有两个感知通道。上行通信保留独立接收流，需要单独的 RX 端口。

同组通道共用第一路的 `rx_cpu_core` 和硬件时间戳。每路仍可分别设定天线、增益、处理核和 `alignment`，对齐量可在正负一帧采样数内调整。多台设备分别接收，跨设备时间同步和射频相位校准仍需单独处理。

发生溢出、短读或时间戳跳变时，整组跳过无法凑齐的窗口。下一组完整采样沿用原来的帧号时间轴，并重新开始相干积累。当主钟频率为采样率的整数倍时，BS 按硬件时钟检查恢复后的采样位置。如果偏离原采样网格，BS 只重启受影响的接收组，在至少 50 ms 后的原帧边界开始采样，并检查恢复后的时间戳。已经对齐的接收流直接续收。其他接收错误连续出现三次也会触发该组重启。

BS 以各联合接收组中最新的完整硬件帧边界为准，按 `radio.tx_ahead_frames` 提前提交下行数据。连续下行和定时 TDD 都使用这个设置。每路的 `alignment` 和处理队列延迟不改变发射帧边界。启动时读取设备时钟。接收暂停时，BS 根据单调时钟经过的时间向前推算最近的硬件时间戳，每 100 ms 重新读取一次设备时钟。接收进度追上后继续跟随接收时间。

发射欠载或迟发后，BS 跳过已错过的发送时隙，在后续帧边界重新定时发射。感知和上行通信接收流保持运行。如果接收暂停期间又发生发射错误，BS 会短暂等待接收恢复再排发，最长等到下一次 100 ms 时钟检查。开启 `radio.timed_burst` 时，各有效发送窗口仍按固定提前量发送。

### `sensing.rx_channels[]` 字段

| 字段 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `usrp_channel` | `int` | `1` | 当前感知路径使用的 USRP RX 通道。 |
| `device_args` | `string` | `""` | 该通道 device args 覆盖。 |
| `clock_source` | `string` | `""` | 该通道时钟源覆盖。 |
| `time_source` | `string` | `""` | 该通道时间源覆盖。 |
| `wire_format` | `string` | `""` | 该通道 wire-format 覆盖。 |
| `rx_gain` | `float` / dB | `30` | 该通道 RX 增益。 |
| `alignment` | `int` / samples | `63` | 该通道的定时对齐校正量。 |
| `rx_antenna` | `string` | `RX2` | RX 天线端口，如 `RX1`、`RX2`、`TX/RX`。 |
| `enable_system_delay_estimation` | `bool` | `false` | 周期执行基于 ZC 的系统时延估计，并关闭该通道常规感知处理。 |
| `enable_sensing_output` | `bool` | 继承输出开关 | 该通道单站感知输出开关。 |
| `rx_cpu_core` | `int` | `-1` | 该通道 RX loop CPU 核。 |
| `processing_cpu_core` | `int` | `-1` | 该通道感知处理 loop CPU 核。 |

### `resource_preview`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `resource_preview.data_resource_blocks[]` | `object[]` | 可选 | payload / sensing-pilot RE 矩形；每项包含 `kind`、`symbol_start`、`symbol_count`、`subcarrier_start`、`subcarrier_count`。 |
| `resource_preview.mask_blocks[]` | `object[]` | 可选 | compact 感知 RE 矩形；每项包含 `symbol_start`、`symbol_count`、`subcarrier_start`、`subcarrier_count`。 |

### `measurement`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `measurement.measurement_enable` | `bool` | `false` | 开启内部 PRBS 测量流量。 |
| `measurement.measurement_mode` | `string` | `internal_prbs` | 测量生成/检查模式。 |
| `measurement.measurement_run_id` | `string` | `""` | 写入测量 CSV 的 run ID。 |
| `measurement.measurement_output_dir` | `string` | `""` | 测量 CSV 输出目录。 |
| `measurement.measurement_payload_bytes` | `int` / bytes | `1024` | 每个测量 payload 字节数。 |
| `measurement.measurement_prbs_seed` | `int` | `0x5A` | 确定性 PRBS payload 种子。 |
| `measurement.measurement_packets_per_point` | `int` | `1` | 每个测量 epoch 发送的 packet 数。 |
| `measurement.measurement_max_packets_per_frame` | `int` | `1` | 每帧最多拉取的测量 packet 数；`0` 表示不限。 |

### `network_output`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `network_output.udp_input_ip` | `string` / IPv4 | `0.0.0.0` | BS 下行业务 UDP 输入绑定 IP。 |
| `network_output.udp_input_port` | `int` | `50000` | BS 下行业务 UDP 输入端口。 |
| `network_output.udp_output_ip` | `string` / IPv4 | `127.0.0.1` | BS 解码上行 UDP 输出目标 IP。 |
| `network_output.udp_output_port` | `int` | `50003` | BS 解码上行 UDP 输出目标端口。 |
| `network_output.udp_egress_pacer_enabled` | `bool` | `false` | 开启解码 UDP 输出速率调节。 |
| `network_output.udp_egress_pacer_target_mbps` | `float` / Mbps | `0` | UDP 输出目标速率；`0` 根据入队速率自动估计。 |
| `network_output.udp_egress_pacer_queue_packets` | `int` | `10240` | UDP 输出调速队列可容纳的数据报数。 |
| `network_output.udp_egress_pacer_max_delay_ms` | `float` / ms | `0` | 最大排队时间；`0` 关闭按年龄丢包。 |
| `network_output.mono_sensing_output_enabled` | `bool` | `true` | 开启单站感知 ZMQ 输出。 |
| `network_output.mono_sensing_ip` | `string` / IPv4 | `0.0.0.0` | 单站感知/control ZMQ 绑定 IP。 |
| `network_output.mono_sensing_port` | `int` | `8888` | 单站感知 PUB 端口。 |
| `network_output.control_port` | `int` | `9999` | 运行时控制 ZMQ ROUTER 端口。 |
| `network_output.uplink_channel_ip` | `string` / IPv4 | `0.0.0.0` | BS 上行信道估计 debug PUB IP。 |
| `network_output.uplink_channel_port` | `int` | `12358` | BS 上行信道估计 debug PUB 端口。 |
| `network_output.uplink_pdf_ip` | `string` / IPv4 | `0.0.0.0` | BS 上行 delay-spectrum debug PUB IP。 |
| `network_output.uplink_pdf_port` | `int` | `12359` | BS 上行 delay-spectrum debug PUB 端口。 |
| `network_output.uplink_constellation_ip` | `string` / IPv4 | `0.0.0.0` | BS 上行星座图 debug PUB IP。 |
| `network_output.uplink_constellation_port` | `int` | `12356` | BS 上行星座图 debug PUB 端口。 |
| `network_output.self_channel_ip` | `string` / IPv4 | `0.0.0.0` | BS self-channel debug PUB IP。 |
| `network_output.self_channel_port` | `int` | `12360` | BS self-channel debug PUB 端口。 |
| `network_output.self_pdf_ip` | `string` / IPv4 | `0.0.0.0` | BS self-delay-spectrum debug PUB IP。 |
| `network_output.self_pdf_port` | `int` | `12361` | BS self-delay-spectrum debug PUB 端口。 |
| `network_output.ertm_debug_ip` | `string` / IPv4 | `0.0.0.0` | eRTM debug PUB IP。 |
| `network_output.ertm_debug_port` | `int` | `12362` | eRTM debug PUB 端口。 |

### `cpu_cores`

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `cpu_cores.downlink_cpu_cores` | `int[]` | `[1,2,3,-1]` | BS 下行核心：TX、调制、LDPC 编码、UDP 接收。 |
| `cpu_cores.uplink_cpu_cores` | `int[]` | `[]` | BS 上行核心：RX ingest、OFDM/LLR 处理、LDPC decode + UDP 输出。 |
| `cpu_cores.main_cpu_core` | `int` | `-1` | 主线程 CPU 核；`-1` 表示不绑定。 |

### `logging`

性能剖析输出与诊断日志统一由层级化 logging 过滤（不再使用 `profiling_modules`）。

| 参数 | 类型/单位 | 典型值 | 说明 |
| :--- | :--- | :--- | :--- |
| `logging.default_level` | `string` | `warn` | 全局级别：`off` / `error` / `warn` / `info` / `debug`。 |
| `logging.force_error` | `bool` | `true` | 不可恢复 `Error` 始终输出。 |
| `logging.timestamps` | `bool` | `false` | 行首加本地时间戳 `HH:MM:SS.uuuuuu`。 |
| `logging.modules` | `map` | `{}` | 按模块覆盖。**诊断**模块继承父级（如 `mod`、`sensing`、`ertm`）。**性能**模块以 `_profiling` 结尾（如 `mod_profiling`），默认关闭，需显式打开。 |

## 感知帧抽取

当较低 STRD 导致感知处理或上位机负载过高时，可设置 `sensing.frame_decimation: 5`，每 5 个完整感知帧（CPI）输出 1 帧。默认 `1` 输出全部帧。上位机的 `Frame every N` 输入框和 `Set` 按钮可在线调整，`Params` 中的 `every=N` 显示后端回报值；在线修改不写回 YAML，启动默认值可通过 config_web_editor 保存。

抽取保留每个输出帧内的符号间隔、采样点数和多普勒无模糊范围，降低画面刷新率。采样、信道估计和 MTI 保持连续；跳过帧的距离–多普勒 FFT、检测及数据发送不再执行，因此主要降低后级处理和传输负载。多通道使用相同的帧选择规则。

单站快速上位机会保留微多普勒滚动历史，按时间戳对帧间缺失采样补零；缺失回波不会恢复，空档可能降低谱峰或引入旁瓣。需要连续观测时使用 `1`。这项设置不改变通信数据传输或射频发射时序。更新后应配套使用同一版本的后端和上位机。
