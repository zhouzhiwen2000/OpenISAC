---
title: OmniSDR USB 收发
description: 在 OpenISAC 中将 OmniCore USB 3 设备配置为 BS 或 UE。
---

在连接 OmniCore USB 3 数据口的主机上运行 OpenISAC。BS 和 UE 预设均使用 3.1 GHz、61.44 MS/s、56 MHz 模拟带宽、QPSK 和内部参考。BS 使用 TX1 和 RX1 进行单站感知。每个进程独占一台无线设备，对端也可以使用 UHD 后端的 USRP，并配置相同的波形参数。

## 安装和启动

安装 SoapySDR 0.8 开发包（Ubuntu 上为 `libsoapysdr-dev`）。编译 OmniCore Host 时启用 `-DOCH_BUILD_SOAPY=ON`，安装插件并启用项目提供的 Linux USB 访问规则。以运行 BS 或 UE 的用户身份确认能读到设备序列号和硬件时间信息。[OmniCore Host 安装说明](https://github.com/Liren66/OmniCore-SDR-Host#gnu-radio-and-soapysdr)

```bash
och info
SoapySDRUtil --find="driver=omnicore"
cmake -S . -B build
cmake --build build --target BS UE -j4
```

CMake 找到开发包后会显示 `OmniSDR backend enabled (SoapySDR)`。

单站感知时，将 `config/BS_OmniSDR.yaml` 复制为 `build/BS.yaml`，进入 `build/` 启动 `./BS`。上位机连接板卡主机的数据端口 8888 和控制端口 9999。预设使用 TX 增益 50 dB、RX 增益 40 dB、对齐 40 个采样点、符号步长 50，启动时关闭 MTI 以观察静态回波。应按实际射频路径调整对齐。快速上位机在连接时会下发界面上的增益、步长和 MTI 设置，保持这些控件与预设一致即可沿用启动值。

若使用第二台无线设备接收下行，在其主机上将 `config/UE_OmniSDR.yaml` 复制为 `build/UE.yaml`，进入 `build/` 目录启动 `./UE`。下行数据由 BS 的 UDP 50000 端口输入，从 UE 的 UDP 50001 端口输出。

## 端口、增益和时间

- 通道 0 对应 TX1 或 RX1，通道 1 对应 TX2 或 RX2。每台设备每个方向可建立一条单通道流。BS 的上行接收和单站感知各需要一条接收流，同时启用时须分配到不同设备。
- 预设使用 `radio_device.device_args: "rx_mask=1,tx_mask=1"`。使用第二个物理通道时，将对应方向的掩码改为 2，通道索引改为 1。连接多块板时添加 `serial=...`。同一块板承担多个角色时，各角色填写相同的设备参数。
- 传输格式填 `sc16`，USB 使用 12 位打包 I/Q。TX 增益范围为 0 到 89.75 dB，步进 0.25 dB。BS 预设使用 50 dB TX 增益，对应 39.75 dB 衰减。
- TX 与 RX 共用采样时钟，对端应使用相同的实际采样率。频偏跟踪在基带调整，射频本振保持固定。
- 两台无线设备独立运行时可使用内部时钟和时间源。需要多机外参考对时时，将 10 MHz 接入 J3、PPS 接入 J6，并将时钟源及时间源均设为 `external`。
- 对端使用 USRP 接收时，将 `downlink.rx_antenna` 设为实际接线端口，例如 X310 RFA 的 `TX/RX`。 在配 UBX 的 X310 上同时启用收发流时，发射天线接 TX/RX，接收天线接 RX2。UBX 在全双工状态下固定从 RX2 接收。[Ettus 子板手册](https://files.ettus.com/manual/page_dboards.html#dboards_ubx)
