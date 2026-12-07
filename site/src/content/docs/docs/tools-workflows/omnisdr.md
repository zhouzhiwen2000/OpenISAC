---
title: Running on OmniCore SDR
description: Use an OmniCore SDR USB 3 radio as an OpenISAC BS or UE.
---

This guide explains how to run OpenISAC on a host connected to an OmniCore SDR USB 3 data port as a BS (monostatic sensing and downlink transmit) or a UE (downlink receive).

OpenISAC provides matching presets in `config/BS_OmniSDR.yaml` and `config/UE_OmniSDR.yaml` with the following defaults:

- **Center frequency**: 3.1 GHz
- **Sample rate / analog bandwidth**: 61.44 MS/s / 56 MHz
- **Modulation**: QPSK
- **Clock and time source**: internal reference (`internal`)
- **BS monostatic sensing ports**: `TX1` transmit, `RX1` receive

Each board is opened by a single OpenISAC process. A BS process can open multiple boards. As long as both ends share identical waveform parameters, the peer can be another OmniCore SDR radio or another radio backend supported by OpenISAC.

## 1. Install the driver and verify the radio

1. Install the SoapySDR 0.8 development package (`libsoapysdr-dev` on Ubuntu).
2. Follow the [OmniCore Host setup guide](https://github.com/Liren66/OmniCore-SDR-Host#gnu-radio-and-soapysdr) to build OmniCore Host with `-DOCH_BUILD_SOAPY=ON`, install the SoapySDR plugin, and enable its Linux USB access rules.
3. Run the following commands as the **same user** who will launch BS or UE, and confirm that both the device serial number and hardware time information are readable:

```bash
och info
SoapySDRUtil --find="driver=omnicore"
```

## 2. Build OpenISAC

Configure and build `BS` and `UE` from the repository root:

```bash
cmake -S . -B build
cmake --build build --target BS UE -j4
```

When CMake finds the SoapySDR development package, it prints `OmniCore SDR backend enabled (SoapySDR)`.

## 3. Run BS and UE

### Monostatic sensing (BS)

On the host connected to the BS radio, copy the preset and start `./BS`:

```bash
cp config/BS_OmniSDR.yaml build/BS.yaml
cd build
./BS
```

Connect the sensing viewer to the BS host on data port `8888` and control port `9999` (see the [Sensing Viewers guide](/docs/tools-workflows/sensing-viewers/)).

Key sensing settings in the BS preset:

| Parameter | YAML field | Preset value | Notes |
| :--- | :--- | :--- | :--- |
| TX gain | `downlink.tx_gain` | `50` | In dB; equivalent to 39.75 dB attenuation |
| RX gain | `sensing.rx_channels[0].rx_gain` | `40` | In dB; sensing receive gain |
| Timing alignment | `sensing.rx_channels[0].alignment` | `40` | In samples; adjust for the actual RF path |
| Symbol stride | `sensing.symbol_stride` | `50` | Default startup stride (`STRD`) |
| MTI filter | `sensing.enable_mti` | `false` | Disabled at startup to observe static returns |

**Note**: The fast viewer pushes its current gain, stride, and MTI controls to the BS upon connecting. Match these controls to the preset before connecting if you want to retain the startup values.

### Downlink reception (UE, optional)

To receive the downlink on a second radio, copy the UE preset on the receiving host and start `./UE`:

```bash
cp config/UE_OmniSDR.yaml build/UE.yaml
cd build
./UE
```

By default, downlink payloads enter **UDP port `50000` on the BS** and leave **UDP port `50001` on the UE**.

## 4. Ports, gain, and timing

### Channel mapping and stream limits

| Logical channel index | Transmit port | Receive port | Direction mask |
| :--- | :--- | :--- | :--- |
| `0` (default) | `TX1` | `RX1` | `1` |
| `1` | `TX2` | `RX2` | `2` |

- The OmniCore SoapySDR driver can open one RX stream and one TX stream per board at the same time. Each stream can carry one or two RF channels. For example, RX1 and RX2 can share one dual-channel RX stream. [OmniCore SoapySDR plugin guide](https://liren66.github.io/OmniCore-SDR-Host/soapy.html)
- The OpenISAC OmniCore SDR backend is temporarily limited to one channel per stream. The monostatic sensing preset needs only one board. TX1 transmits and RX1 receives the echoes.
- When BS runs monostatic sensing and uplink reception together, it opens a separate RX stream for each task. This currently requires two OmniCore SDR boards on the BS host. For example, board A transmits on TX1 and receives sensing echoes on RX1, while board B receives the UE uplink on its own RX1. Set board A’s serial number in `radio_device.device_args` and board B’s in `uplink.rx_device_args`.
- **Selecting the second channel**: The presets use `radio_device.device_args: "rx_mask=1,tx_mask=1"`. To use the second physical channel (`TX2` or `RX2`), change the corresponding direction mask to `2` and set the channel index to `1`.
- **Multiple boards and roles**: When several boards are attached to the same host, add `serial=...` to `device_args` to select the target radio. When one board serves multiple roles, reuse identical device arguments for each role.

### Wire format and transmit gain

- **Wire format**: Use `sc16` in the wire-format fields. OmniCore SDR packs 12-bit I/Q samples over USB.
- **TX gain**: Ranges from `0` to `89.75 dB` in `0.25 dB` steps. The BS preset TX gain of `50 dB` corresponds to `39.75 dB` attenuation.

### Sample clock, frequency tracking, and external reference

- **Shared sample clock**: TX and RX share one sample clock. Configure the peer with the same actual sample rate.
- **Frequency tracking**: Software frequency-offset tracking adjusts the baseband while the RF LO stays fixed.
- **Clock and time sources**: The presets use `internal`. To align hardware timestamps across boards in one BS process, distribute the same **10 MHz reference to J3** and the same **1 PPS signal to J6** on each board. Set `clock_time.clock_source` and `clock_time.time_source` to `external`. The BS sets each board’s counter to zero on the same PPS edge.
- OpenISAC does not run the OmniCore daisy-chain or AD9361 multichip synchronization (MCS) sequence. For repeatable RF phase across boards, use a shared LO or calibrate with a common RF signal after tuning. [OmniCore SDR multi-board synchronization guide](https://liren66.github.io/OmniCore-SDR-Host/multi-board-sync.html)

### Interoperating with another radio backend

When receiving on a peer radio with a different backend, set `downlink.rx_antenna` to match the physically connected port (see the [UE YAML reference](/docs/reference/ue-yaml/) and the peer hardware's antenna port guide).
