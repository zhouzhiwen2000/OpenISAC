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

For single-board 1T2R monostatic sensing, use `config/BS_OmniSDR_1T2R.yaml` (see Section 4). Each board is opened by a single OpenISAC process. A BS process can open multiple boards. As long as both ends share identical waveform parameters, the peer can be another OmniCore SDR radio or another radio backend supported by OpenISAC.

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

### Channel mapping and multi-channel streams

| Logical channel index | Transmit port | Receive port | Direction mask (`tx_mask` / `rx_mask`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `0` (default) | `TX1` | `RX1` | `1` | First port only |
| `1` | `TX2` | `RX2` | `2` | Second port only |
| `0,1` or `1,0` | `TX1` + `TX2` | `RX1` + `RX2` | `3` | Dual-channel mode; one planar buffer per port in the caller's chosen order |

- **Channel selection and transmit streaming**: Each board can run one native TX stream and one native RX stream concurrently, with one or two ports in either direction; the same port cannot be opened twice simultaneously. Dual-channel transmission must request both ports in a single `get_tx_stream` call (two separate TX streams cannot be open on the same board at once) and submit two separate planar IQ buffers in one `send` call with a shared sample count per port, start time, and burst boundary. The BS downlink and UE uplink each generate a single waveform and select the output port with `tx_channel` in YAML.
- **Two ways to receive**:
  - **Single dual-channel stream**: For strictly paired samples, open one dual-channel RX stream; each `recv` fills both planar buffers in `StreamArgs::channels` order with a shared first-sample timestamp.
  - **Two independent single-channel streams**: Two receivers can also open distinct RX ports (`0` and `1`) and schedule, stop, or restart their own captures independently. Create all required streams before transfers start in either direction so the backend can merge `rx_mask` automatically. Once transfers begin on either direction, the channel layout and USB bit width are locked; pre-configure `rx_mask=3` in `device_args` if a second receiver needs to join while streaming.
- **Shared vs. independent RF settings**: The whole board shares a sample clock and hardware timestamp counter. Ports in the same direction share an RF center frequency (LO) and analog bandwidth. TX gain, RX gain, and baseband frequency offset can be configured per port, and sensing timing alignment (`alignment`) can be configured per receiver. Use separate boards when two receive tasks require different RF center frequencies (such as FDD uplink and downlink on separate carriers).
- **Switching single-channel ports**: The single-channel presets (`config/BS_OmniSDR.yaml` and `config/UE_OmniSDR.yaml`) default to `radio_device.device_args: "rx_mask=1,tx_mask=1"`. To use the second port (`TX2` or `RX2`), change the relevant channel index to `1` (BS: `downlink.tx_channel`, `sensing.rx_channels[].usrp_channel`, `uplink.rx_channel`; UE: `downlink.rx_channel`, `uplink.tx_channel`), and update the matching direction mask to `2` for clarity (the backend also updates the mask to match the selected index when streams are created before transfers start). In 12-bit (`sc16`) mode, avoid setting `rx_mask=3` for single-channel reception unless a second receiver must join mid-stream, as it still consumes dual-channel USB receive bandwidth.
- **Single-board 1T2R preset**: For single-board 1T2R monostatic sensing, copy `config/BS_OmniSDR_1T2R.yaml` to `build/BS.yaml`. It defaults to `rx_mask=3,tx_mask=1` and `sc16` (packed 12-bit I/Q), transmitting continuously on `TX1` (`downlink.tx_channel: 0`) while receiving simultaneously on `RX1` and `RX2` (`usrp_channel` `0` and `1`). Because streaming three 12-bit channels requires more USB bandwidth, this preset sets the sample rate to `58.5 MS/s` per channel (with `56 MHz` analog bandwidth). If overflows still occur, lower `rf_sampling.sample_rate` and adjust `rf_sampling.bandwidth` accordingly. If you need up to `61.44 MS/s` and 8-bit quantization is acceptable, switch to `sc8` mode as described in the next section.
- **Multiple boards and shared roles**: When several boards are attached to one host, add `serial=...` (from `och find`) to each board's `device_args`. When one board handles multiple roles within the same BS process, set `radio_device.device_args` once and leave the per-role override fields empty. If you do specify overrides separately, the strings must match **character for character** (including key order, masks, and options such as `sync_mode`) and must not have conflicting clock/time sources; otherwise OpenISAC treats them as separate devices and fails when attempting to open the same board twice.

### Wire format and gain

- **Host sample format (C++ API)**: RX supports `fc32` only; TX supports both `fc32` and `sc16` for single- and dual-channel streams.
- **USB wire format**: `wire_format` accepts `sc16` (packed 12-bit I/Q, default) and `sc8` (8-bit I/Q, using the fixed two-TX, two-RX physical layout `rx_mask=3,tx_mask=3`). When left empty, a stream inherits `sc8` if another active stream on the board already uses 8-bit mode, and defaults to `sc16` otherwise. All active streams on the same board must use the same USB bit width, which is locked once transfers begin in either direction.
- **BS 8-bit configuration**: To transmit a single BS downlink waveform and receive two sensing channels in 8-bit mode, start from `config/BS_OmniSDR_1T2R.yaml`, set both `downlink.wire_format_tx` and `sensing.rx_wire_format` to `sc8` (along with `uplink.rx_wire_format` if uplink RX shares the board, and any per-channel `sensing.rx_channels[].wire_format` override), and optionally raise `rf_sampling.sample_rate` up to `61.44 MS/s`. The backend switches the physical layout to `rx_mask=3,tx_mask=3` automatically (you can also write it explicitly in `radio_device.device_args`). The unused TX port receives zero-valued I/Q samples and still consumes USB bandwidth.
- **TX gain**: Ranges from `0` to `89.75 dB` in `0.25 dB` steps. The BS preset TX gain of `50 dB` corresponds to `39.75 dB` attenuation.
- **RX gain**: Adjustable in `1 dB` steps, with the range determined by the RF center frequency: `-3` to `73 dB` at `≤ 1.3 GHz`, `-3` to `71 dB` above `1.3 GHz` up to `4 GHz`, and `-3` to `62 dB` above `4 GHz`. Setting `rx_gain` disables AGC and switches the receiver to manual gain mode.

### Sending two independent waveforms (C++ API)

When calling `radio::IDevice` directly, specify the port order in `StreamArgs::channels`. In the example below, the first buffer goes to `TX2` and the second goes to `TX1`. The TX host format may be `"fc32"` or `"sc16"`, and the USB wire format may be `"sc16"` or `"sc8"`. The return value counts samples accepted per port, and a timed burst shares a single transmit acknowledgement across the pair.

```cpp
radio::StreamArgs args("fc32", "sc16");
args.channels = {1, 0};
auto tx = device->get_tx_stream(args);
const radio::sample_t* buffers[] = {tx2_iq.data(), tx1_iq.data()};
size_t accepted = tx->send(buffers, samples_per_port, metadata, timeout);
```

### Sample clock, frequency tracking, and external reference

- **Shared sample clock**: TX and RX share one sample clock (`2.5` to `61.44 MS/s`). Configure the peer with the same actual sample rate.
- **Frequency tracking**: Software frequency-offset tracking adjusts the baseband while the RF LO stays fixed.
- **Clock and time sources**: The presets use `internal`. To align hardware timestamps across boards in one BS process, distribute the same **10 MHz reference to J3** and the same **1 PPS signal to J6** on each board. Set `clock_time.clock_source` and `clock_time.time_source` to `external`. The BS sets each board’s counter to zero on the same PPS edge.
- **Native multi-board synchronization**: In a BS using two or more boards, append `sync_mode=common` or `sync_mode=chain` to the TX board’s device arguments. Select each board by serial number and use firmware that advertises `sync=1`. OCH synchronizes the boards after RF configuration and before streaming. In common-reference mode, distribute 10 MHz to J3 and PPS to J6 on every board. In chain mode, connect J13 on each board to J3 on the next board. Select the master’s reference with `clock_time.clock_source`.
- **AD9361 multichip synchronization (MCS)**: Both native modes enable MCS by default. Fan out the TX board’s J9 trigger to J1 on every board, including the TX board. For common-reference wiring with only 10 MHz and PPS, use `sync_mode=common,mcs=0`. Chain mode needs the J9-to-J1 fanout even with MCS disabled. For cross-board phase measurements, calibrate the relative phase with a common RF signal after tuning. [OmniCore SDR multi-board synchronization guide](https://liren66.github.io/OmniCore-SDR-Host/multi-board-sync.html)

### Interoperating with another radio backend

When receiving on a peer radio with a different backend, set `downlink.rx_antenna` to match the physically connected port (see the [UE YAML reference](/docs/reference/ue-yaml/) and the peer hardware's antenna port guide).
