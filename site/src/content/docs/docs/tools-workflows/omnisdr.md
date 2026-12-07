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

1. Install OmniCore Host (OCH) 1.0.2 or later in the 1.x series, including its C SDK, and enable the Linux USB access rules. [OmniCore Host installation guide](https://liren66.github.io/OmniCore-SDR-Host/install.html)
2. On the radio host, run the following commands as the same user who will launch BS or UE. Check the board serial number, USB link speed and hardware timestamp support.

```bash
och find
och info
```

## 2. Build OpenISAC

Configure and build `BS` and `UE` from the repository root:

```bash
cmake -S . -B build
cmake --build build --target BS UE -j4
```

CMake prints `OmniCore SDR backend enabled (native OCH)` when it finds the SDK. For an installation outside the system search path, add `-DCMAKE_PREFIX_PATH=/path/to/omnicore` to the configure command.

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

- An OmniCore SDR board can open one native RX stream and one native TX stream simultaneously. Each OCH stream can carry one or two channels.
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
- **Native multi-board synchronization.** In a BS using two or more boards, append `sync_mode=common` or `sync_mode=chain` to the TX board’s device arguments. Select each board by serial number and use firmware that advertises `sync=1`. OCH synchronizes the boards after RF configuration and before streaming. In common-reference mode, distribute 10 MHz to J3 and PPS to J6 on every board. In chain mode, connect J13 on each board to J3 on the next board. Select the master’s reference with `clock_time.clock_source`.
- **AD9361 multichip synchronization (MCS).** Both native modes enable MCS by default. Fan out the TX board’s J9 trigger to J1 on every board, including the TX board. For common-reference wiring with only 10 MHz and PPS, use `sync_mode=common,mcs=0`. Chain mode needs the J9-to-J1 fanout even with MCS disabled. For cross-board phase measurements, calibrate the relative phase with a common RF signal after tuning. [OmniCore SDR multi-board synchronization guide](https://liren66.github.io/OmniCore-SDR-Host/multi-board-sync.html)

### Interoperating with another radio backend

When receiving on a peer radio with a different backend, set `downlink.rx_antenna` to match the physically connected port (see the [UE YAML reference](/docs/reference/ue-yaml/) and the peer hardware's antenna port guide).
