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

如需单板一发两收单站感知，可使用 `config/BS_OmniSDR_1T2R.yaml`（详见第 4 节）。每块板卡由一个 OpenISAC 进程独占，一个 BS 进程可以使用多块板卡。只要两端波形参数一致，对端既可以是另一台 OmniCore SDR 设备，也可以是 OpenISAC 支持的其他射频后端。

## 1. 安装驱动并检查设备

1. 安装 OmniCore Host（OCH）1.0.2 或更新的 1.x 版本，包含 C SDK，并启用 Linux USB 访问规则。[OmniCore Host 安装指南](https://liren66.github.io/OmniCore-SDR-Host/zh-CN/install.html)
2. 在板卡主机上，以运行 BS 或 UE 的用户身份执行以下命令，检查设备序列号、USB 链路速率和硬件时间戳能力。

```bash
och find
och info
```

## 2. 编译 OpenISAC

在仓库根目录配置并编译 `BS` 与 `UE`：

```bash
cmake -S . -B build
cmake --build build --target BS UE -j4
```

CMake 找到 SDK 后会显示 `OmniCore SDR backend enabled (native OCH)`。如果 SDK 安装在自定义目录，在配置命令中加入 `-DCMAKE_PREFIX_PATH=/path/to/omnicore`。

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

### 通道映射与多通道流

| 逻辑通道索引 | 发射端口 | 接收端口 | 对应方向掩码（`tx_mask` / `rx_mask`） | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0`（默认） | `TX1` | `RX1` | `1` | 仅启用第 1 路 |
| `1` | `TX2` | `RX2` | `2` | 仅启用第 2 路 |
| `0,1` 或 `1,0` | `TX1` + `TX2` | `RX1` + `RX2` | `3` | 双通道模式，缓冲区顺序由调用方指定 |

- **通道选择与发射方式**：每块板卡可同时运行一条原生 TX 流和一条原生 RX 流，每个方向支持 1 或 2 个端口，同一端口不可重复打开。双通道发射须在同一次建流中申请两个端口（不支持在同一板卡上同时打开两条独立 TX 流），并通过单次 `send` 提交两组独立的分通道 I/Q 缓冲区，两路共用每端口样点数、起发时刻及突发边界。现有 BS 下行和 UE 上行各自产生一路波形，通过 YAML 中的 `tx_channel` 选择发射端口。
- **两种接收方式**：
  - **单条双通道流**：需要严格成对的样点时，通过一条双通道 RX 流调用单次 `recv`，按 `StreamArgs::channels` 顺序返回两组缓冲区及共同的首样点时间戳。
  - **两条独立单通道流**：两个接收任务也可各自打开不同端口（`0` 与 `1`），独立控制定时启动、停止与重启。在任一方向开始收发前创建好所有所需流，后端会自动合并 `rx_mask`；任一方向开始传输后，通道布局与 USB 位宽即锁定，如需在运行中途接入第二个接收流，请预先在 `device_args` 中设置 `rx_mask=3`。
- **共享与独立射频参数**：整板共用采样时钟与硬件时间戳；同一方向的两个端口共用射频中心频率（本振）和模拟带宽。发射增益、接收增益和基带频偏均可按端口独立设置，感知定时对齐量（`alignment`）按接收通道设置。若同一方向的两个接收任务需要不同的射频中心频率（例如 FDD 上行与下行异频），请分配到不同板卡。
- **切换单通道端口**：单通道预设（`config/BS_OmniSDR.yaml`、`config/UE_OmniSDR.yaml`）默认使用 `radio_device.device_args: "rx_mask=1,tx_mask=1"`。如需改用第二路端口（`TX2` 或 `RX2`），将对应角色的通道索引改为 `1`（BS：`downlink.tx_channel`、`sensing.rx_channels[].usrp_channel`、`uplink.rx_channel`；UE：`downlink.rx_channel`、`uplink.tx_channel`），并建议同步将对应方向掩码改为 `2`（在开始传输前建流时，后端也会按通道索引更新掩码）。在 12 位（`sc16`）模式下，仅使用单路接收且无需中途动态接入第二路接收时，请勿设置 `rx_mask=3`，以免额外占用 USB 接收带宽。
- **单板一发两收预设**：需要单板 1T2R 单站感知时，可将 `config/BS_OmniSDR_1T2R.yaml` 复制为 `build/BS.yaml`。该预设默认使用 `rx_mask=3,tx_mask=1` 与 `sc16`（12 位打包 I/Q），由 `TX1`（`downlink.tx_channel: 0`）连续发射，`RX1` 和 `RX2`（`usrp_channel` 分别为 `0` 和 `1`）同步接收。由于三路 12 位收发对 USB 带宽要求更高，预设将每路采样率设为 `58.5 MS/s`（模拟带宽 `56 MHz`）；若仍出现溢出，可继续降低 `rf_sampling.sample_rate` 并相应下调 `rf_sampling.bandwidth`。如需最高 `61.44 MS/s` 且可接受 8 位量化精度，可改用下一节的 `sc8` 模式。
- **多板与同一板卡多角色**：同一主机连接多块板卡时，在各板 `device_args` 中添加 `serial=...`（可通过 `och find` 查看）指定目标设备。在同一 BS 进程中让同一块板卡承担多个角色时，建议统一配置 `radio_device.device_args` 并将各角色的设备参数覆盖项留空；若需分别填写，字符串必须**完全一致**（包括键顺序、掩码及 `sync_mode` 等参数），且时钟与时间源设置不能冲突，否则 OpenISAC 会将其视为不同设备并因重复打开同一板卡而失败。

### 传输格式与增益

- **主机样本格式（C++ 接口）**：RX 仅支持 `fc32`；TX 同时支持 `fc32` 与 `sc16`（单通道与双通道均支持）。
- **USB 传输格式**：`wire_format` 支持 `sc16`（12 位打包 I/Q，默认）与 `sc8`（8 位 I/Q，底层固定采用 `rx_mask=3,tx_mask=3` 的两发两收物理布局）；留空时，若板卡上已有活动流使用 8 位则自动沿用 `sc8`，否则使用 `sc16`。同一板卡上所有活动流必须使用相同的 USB 位宽，并在任一方向开始传输后锁定。
- **BS 8 位模式配置**：如需在 BS 上以 8 位传输单路下行波形与两路感知接收，可基于 `config/BS_OmniSDR_1T2R.yaml`，将 `downlink.wire_format_tx` 与 `sensing.rx_wire_format` 均设为 `sc8`（若启用同板上行接收，同步将 `uplink.rx_wire_format` 设为 `sc8`；若设置了单通道 `sensing.rx_channels[].wire_format` 覆盖项，也须保持一致），并可按需将 `rf_sampling.sample_rate` 调至最高 `61.44 MS/s`。后端会自动启用 `rx_mask=3,tx_mask=3` 物理布局（也可在 `radio_device.device_args` 中显式写出）。未选作波形输出的 TX 端口会填充零值 I/Q，并仍占用对应 USB 带宽。
- **TX 增益**：可调范围为 `0` 到 `89.75 dB`，步进 `0.25 dB`。BS 预设的 `50 dB` TX 增益对应 `39.75 dB` 衰减。
- **RX 增益**：步进 `1 dB`，可调范围随射频中心频率变化：`≤ 1.3 GHz` 为 `-3` 至 `73 dB`，`> 1.3 GHz` 且 `≤ 4 GHz` 为 `-3` 至 `71 dB`，`> 4 GHz` 为 `-3` 至 `62 dB`。显式设置接收增益时，后端会自动关闭 AGC 并切换为手动增益模式。

### 发送两路独立波形（C++ 接口）

直接调用 `radio::IDevice` 时，建流阶段通过 `StreamArgs::channels` 指定端口顺序。下面示例将第一组样点发往 `TX2`，第二组发往 `TX1`；TX 主机格式可选 `"fc32"` 或 `"sc16"`，USB 传输格式可选 `"sc16"` 或 `"sc8"`。返回值是每个端口接受的样点数，整组定时突发共用一次发射确认。

```cpp
radio::StreamArgs args("fc32", "sc16");
args.channels = {1, 0};
auto tx = device->get_tx_stream(args);
const radio::sample_t* buffers[] = {tx2_iq.data(), tx1_iq.data()};
size_t accepted = tx->send(buffers, samples_per_port, metadata, timeout);
```

### 采样时钟、频偏与外参考对时

- **共用采样时钟**：TX 与 RX 共用同一采样时钟（`2.5` 至 `61.44 MS/s`），对端应配置相同的实际采样率。
- **频偏跟踪**：频偏跟踪在基带完成调整，运行期间射频本振保持固定。
- **时钟与时间源**：预设使用内部参考（`internal`）。如需让同一个 BS 进程中的多块板卡对齐硬件时间戳，将同源的 **10 MHz 参考信号分配至各板 J3**，将同一个 **1 PPS 信号分配至各板 J6**，并将 `clock_time.clock_source` 和 `clock_time.time_source` 均设为 `external`。BS 会让各板的计数器在同一个 PPS 边沿归零。
- **原生多板同步**：同一个 BS 使用两块及以上板卡时，在 TX 主板的设备参数中追加 `sync_mode=common` 或 `sync_mode=chain`，用序列号区分各板。各板固件均须支持 `sync=1`。BS 完成射频配置后、启动收发前，会调用 OCH 同步整组板卡。公共参考模式下，将 10 MHz 分配至各板 J3，PPS 分配至各板 J6。菊花链模式下，每块板的 J13 接下一块板的 J3，主板的参考源由 `clock_time.clock_source` 选择。
- **AD9361 多芯片同步（MCS）**：两种原生模式默认启用 MCS，将 TX 主板 J9 的触发信号通过缓冲器分配至各板 J1，包括主板自身。公共参考模式若只接了 10 MHz 和 PPS，使用 `sync_mode=common,mcs=0`。菊花链模式即使关闭 MCS，也需要将 J9 分配至各板 J1。跨板测量需要比较射频相位时，请在调谐后用同一射频信号校准各板的相对相位。[OmniCore SDR 多板同步指南](https://liren66.github.io/OmniCore-SDR-Host/zh-CN/multi-board-sync.html)

### 与其他射频设备互通

对端使用其他射频设备接收时，请按实际天线接线配置 `downlink.rx_antenna`（详见 [UE YAML 参考](/zh-cn/docs/reference/ue-yaml/) 及对应硬件的天线端口说明）。
