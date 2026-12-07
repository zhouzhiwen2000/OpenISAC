---
title: 在 OmniCore SDR 上运行
description: 在 OpenISAC 中将 OmniCore SDR USB 3 设备配置为 BS 或 UE。
---

本页介绍如何在连接 OmniCore SDR USB 3 数据口的主机上运行 OpenISAC，将其配置为 BS（单站感知与下行发射）或 UE（下行接收）。

OpenISAC 提供了配套的 `config/BS_OmniSDR.yaml` 与 `config/UE_OmniSDR.yaml` 预设，默认参数如下：

- **中心频率**：3.1 GHz
- **采样率 / 模拟带宽**：61.44 MS/s / 56 MHz
- **调制方式**：QPSK
- **时钟与时间源**：内部参考（`internal`）
- **BS 单站感知端口**：`TX1` 发射、`RX1` 接收

每块板卡由一个 OpenISAC 进程独占，一个 BS 进程可以使用多块板卡。只要两端波形参数一致，对端既可以是另一台 OmniCore SDR 设备，也可以是 OpenISAC 支持的其他射频后端。

## 1. 安装驱动并检查设备

1. 安装 SoapySDR 0.8 开发包（Ubuntu 上安装 `libsoapysdr-dev`）。
2. 参考 [OmniCore Host 安装说明](https://github.com/Liren66/OmniCore-SDR-Host#gnu-radio-and-soapysdr)，编译 OmniCore Host 时启用 `-DOCH_BUILD_SOAPY=ON`，安装 SoapySDR 插件并启用项目提供的 Linux USB 访问规则。
3. 以运行 BS 或 UE 的**同一用户身份**执行以下命令，确认能读取到设备序列号和硬件时间信息：

```bash
och info
SoapySDRUtil --find="driver=omnicore"
```

## 2. 编译 OpenISAC

在仓库根目录配置并编译 `BS` 与 `UE`：

```bash
cmake -S . -B build
cmake --build build --target BS UE -j4
```

若 CMake 正确找到 SoapySDR 开发包，配置输出中会显示 `OmniCore SDR backend enabled (SoapySDR)`。

## 3. 启动运行

### 单站感知（BS）

在连接 BS 设备的主机上复制预设配置并启动 `./BS`：

```bash
cp config/BS_OmniSDR.yaml build/BS.yaml
cd build
./BS
```

启动后，使用上位机连接 BS 主机的数据端口 `8888` 和控制端口 `9999` 即可查看感知结果（详见[感知界面操作指南](/zh-cn/docs/tools-workflows/sensing-viewers/)）。

BS 预设的关键感知参数如下：

| 参数 | YAML 字段 | 预设值 | 说明 |
| :--- | :--- | :--- | :--- |
| TX 增益 | `downlink.tx_gain` | `50` | 单位 dB，对应 39.75 dB 发射衰减 |
| RX 增益 | `sensing.rx_channels[0].rx_gain` | `40` | 单位 dB，感知接收增益 |
| 定时对齐 | `sensing.rx_channels[0].alignment` | `40` | 单位为采样点，需按实际射频路径调整 |
| 符号步长 | `sensing.symbol_stride` | `50` | 启动时的默认步长（STRD） |
| 动目标显示（MTI） | `sensing.enable_mti` | `false` | 启动时关闭，便于观察静态回波 |

**注意**：快速感知界面在连接时会自动下发界面当前的增益、步长和 MTI 设置。若希望沿用上述启动值，请先将这些控件调整为与预设一致。

### 下行接收（UE，可选）

如需使用第二台无线设备接收下行信号，在接收端主机上复制 UE 预设并启动 `./UE`：

```bash
cp config/UE_OmniSDR.yaml build/UE.yaml
cd build
./UE
```

默认下行数据由 **BS 的 UDP `50000` 端口**输入，解码后从 **UE 的 UDP `50001` 端口**输出。

## 4. 端口、增益与时钟说明

### 通道映射与单流限制

| 逻辑通道索引 | 发射端口 | 接收端口 | 对应方向掩码 |
| :--- | :--- | :--- | :--- |
| `0`（默认） | `TX1` | `RX1` | `1` |
| `1` | `TX2` | `RX2` | `2` |

- OmniCore 的 SoapySDR 驱动允许每块板卡同时打开一条 RX 流和一条 TX 流，每条流可包含一个或两个射频通道。例如，RX1 和 RX2 可以共用一条双通道 RX 流。[OmniCore SoapySDR 插件说明](https://liren66.github.io/OmniCore-SDR-Host/zh-CN/soapy.html)
- OpenISAC 的 OmniCore SDR 后端暂时只支持每条流一个通道。使用单站感知预设时，一块板就够了，TX1 发射，RX1 接收回波。
- BS 同时启用单站感知和上行接收时，会为两项任务分别打开一条 RX 流。目前需要在 BS 主机上连接两块 OmniCore SDR。例如，A 板用 TX1 发射、RX1 接收感知回波，B 板用 RX1 接收 UE 发来的上行信号。在 `radio_device.device_args` 中指定 A 板的序列号，在 `uplink.rx_device_args` 中指定 B 板的序列号。
- **切换物理通道**：预设使用 `radio_device.device_args: "rx_mask=1,tx_mask=1"`。如需改用第二路物理通道（`TX2` 或 `RX2`），请将对应方向的掩码改为 `2`，并把相应通道索引改为 `1`。
- **多板与多角色**：同一主机连接多块板卡时，在 `device_args` 中添加 `serial=...` 指定目标设备。若同一块板卡承担多个角色，各角色应填写完全相同的设备参数。

### 传输格式与发射增益

- **传输格式**：传输格式字段统一填写 `sc16`；USB 链路底层采用 12 位打包 I/Q 传输。
- **TX 增益**：可调范围为 `0` 到 `89.75 dB`，步进 `0.25 dB`。BS 预设的 `50 dB` TX 增益对应 `39.75 dB` 衰减。

### 采样时钟、频偏与外参考对时

- **共用采样时钟**：TX 与 RX 共用同一采样时钟，对端应配置相同的实际采样率。
- **频偏跟踪**：频偏跟踪在基带完成调整，运行期间射频本振保持固定。
- **时钟与时间源**：预设使用内部参考（`internal`）。如需让同一个 BS 进程中的多块板卡对齐硬件时间戳，将同源的 **10 MHz 参考信号分配至各板 J3**，将同一个 **1 PPS 信号分配至各板 J6**，并将 `clock_time.clock_source` 和 `clock_time.time_source` 均设为 `external`。BS 会让各板的计数器在同一个 PPS 边沿归零。
- OpenISAC 尚未接入 OmniCore 的菊花链同步和 AD9361 多芯片同步（MCS）流程。跨板测量需要可重复的射频相位时，可共享本振，或在调谐后用同一个射频信号校准。[OmniCore SDR 多板同步指南](https://liren66.github.io/OmniCore-SDR-Host/zh-CN/multi-board-sync.html)

### 与其他射频设备互通

对端使用其他射频设备接收时，请按实际天线接线配置 `downlink.rx_antenna`（详见 [UE YAML 参考](/zh-cn/docs/reference/ue-yaml/) 及对应硬件的天线端口说明）。
