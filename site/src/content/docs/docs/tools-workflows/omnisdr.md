---
title: OmniSDR USB Radio
description: Use an OmniCore USB 3 radio as an OpenISAC BS or UE.
---

Run OpenISAC on the computer connected to the radio's USB 3 data port. The BS and UE presets use 3.1 GHz, 61.44 MS/s, a 56 MHz analog bandwidth, QPSK and internal references. The BS uses TX1 and RX1 for monostatic sensing. Each process opens its own radio. A USRP peer can use the same waveform with the UHD backend.

## Install and select the radio

Install the SoapySDR 0.8 development package (`libsoapysdr-dev` on Ubuntu). Build OmniCore Host with `-DOCH_BUILD_SOAPY=ON`, install its plugin and enable its Linux USB access rule. Check that the user running BS or UE can see the serial and hardware time. [OmniCore Host setup](https://github.com/Liren66/OmniCore-SDR-Host#gnu-radio-and-soapysdr)

```bash
och info
SoapySDRUtil --find="driver=omnicore"
cmake -S . -B build
cmake --build build --target BS UE -j4
```

CMake reports `OmniSDR backend enabled (SoapySDR)` when it finds the development package.

For monostatic sensing, copy `config/BS_OmniSDR.yaml` to `build/BS.yaml` and run `./BS` from `build/`. Connect the viewer to the radio host on data port 8888 and control port 9999. The preset uses TX gain 50 dB, RX gain 40 dB, alignment 40 samples and symbol stride 50, with MTI disabled for static returns. Adjust alignment for the RF path. The fast viewer sends its gain, stride and MTI settings on connection. Match these controls to the preset to retain the startup values.

To receive the downlink on a second radio, copy `config/UE_OmniSDR.yaml` to its host’s `build/UE.yaml` and run `./UE` from that directory. Downlink payloads enter UDP port 50000 on the BS and leave port 50001 on the UE.

## Ports, gain and timing

- Channel 0 selects TX1 or RX1. Channel 1 selects TX2 or RX2. One board supplies one stream per direction and one channel per stream. BS uplink reception and monostatic sensing each need a receive stream. Use separate boards when enabling both.
- The presets use `radio_device.device_args: "rx_mask=1,tx_mask=1"`. Use mask 2 for the second physical channel in that direction and change the corresponding channel index to 1. Add `serial=...` when several boards are connected. Reuse identical device arguments for roles sharing a board.
- Use `sc16` in the wire-format fields. OmniCore packs 12-bit I/Q on USB. TX gain ranges from 0 to 89.75 dB in 0.25 dB steps. The BS preset uses 50 dB TX gain, equivalent to 39.75 dB attenuation.
- TX and RX share one sample clock. Match the applied sample rate to the peer. Software frequency tracking adjusts the baseband while the RF LO stays fixed.
- Use internal clock and time sources for free-running radios. To align multiple radios with external references, connect 10 MHz to J3 and PPS to J6, then select `external` for both sources.
- When receiving on a USRP peer, set `downlink.rx_antenna` to the connected port, for example `TX/RX` on X310 RFA. On an X310 with a UBX, connect TX/RX for transmission and RX2 for reception when running both streams. The UBX selects RX2 in full duplex. [Ettus daughterboard manual](https://files.ettus.com/manual/page_dboards.html#dboards_ubx)
