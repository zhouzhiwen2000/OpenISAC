<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_light.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/logo.svg">
    <img src="docs/images/logo.svg" alt="OpenISAC Logo" width="400">
  </picture>
</p>

# OpenISAC

[![Official Group Website: www.yzgroup.top](https://img.shields.io/badge/Official_Group_Website-www.yzgroup.top-00695C)](https://www.yzgroup.top)

**Developed by Prof. Yong Zeng's Research Group, Southeast University (东南大学曾勇教授课题组).**<br>
Official Group Website: **[www.yzgroup.top](https://www.yzgroup.top)**

[中文版本](README_zh.md) | [Changelog](CHANGELOG.md)

OpenISAC is a real-time OFDM platform for integrated sensing and communication (ISAC), built for academic experiments and rapid PHY iteration.

It is designed for the common gap between simulation code and full standard stacks: simple enough to modify quickly, but complete enough to run over the air with USRP hardware.

If your goal is "idea -> OTA experiment" with a minimal and readable codebase, this repository is a good fit. If you need Wi-Fi/5G NR interoperability or a production-grade protocol stack, it is not.

## Highlights

- Real-time OFDM communication plus monostatic and bistatic sensing
- Configurable BPSK, QPSK, 8PSK, 16QAM, 32QAM and 64QAM payload modulation for both link directions
- Short LDPC at rates 1/2 (default), 2/3 and 3/4. Uplink and downlink also support 16,200-bit long LDPC and optional BCH correction with CRC-24.
- Over-the-air synchronization support for bistatic experiments
- Optional [LoS phase reference](https://openisac.zzw123app.top/docs/reference/ue-yaml/#los-phase-reference) improves sensing with less stable clocks; requires LoS between transmitter and receiver and no relative motion between them (YAML option, restart required).
- C++ backend for the radio path and Python frontend tools for visualization
- Docker deployment with host networking and UHD 4.11; configured USRPs use UHD's device-specific image updates by default, with terminal warnings for MPM version mismatches
- YAML-based runtime configuration with sample presets for X310/B210, adaptable to other UHD-supported USRPs
- Included utilities for CPU isolation, plotting, web-based config editing, and process control

## At a Glance

| Component | Main entry points | Purpose |
| :--- | :--- | :--- |
| BS backend | `BS`, `config/BS_*.yaml` | Transmit OFDM frames, ingest UDP payloads, and output monostatic sensing data |
| UE backend | `UE`, `config/UE_*.yaml` | Receive and decode frames, output payload data, and run bistatic sensing |
| Frontend tools | `scripts/plot_*.py`, `scripts/config_web_editor.py` | Visualize sensing/channel results and edit runtime configs |

## Quick Navigation

- [Contributor setup and source style](CONTRIBUTING.md)
- Documentation: [English manual](https://openisac.zzw123app.top/docs/) and [Chinese manual](https://openisac.zzw123app.top/zh-cn/docs/)
- Setup and installation: [Hardware](https://openisac.zzw123app.top/docs/getting-started/hardware/), [Installation](https://openisac.zzw123app.top/docs/getting-started/installation/), [Build](https://openisac.zzw123app.top/docs/getting-started/build/)
- [Docker deployment](https://openisac.zzw123app.top/docs/getting-started/docker/)
- First end-to-end run: [First OTA Run](https://openisac.zzw123app.top/docs/getting-started/first-ota-run/)
- Runtime configuration: [BS YAML Reference](https://openisac.zzw123app.top/docs/reference/bs-yaml/) and [UE YAML Reference](https://openisac.zzw123app.top/docs/reference/ue-yaml/)
- USRP-free simulation: [Channel Simulator](https://openisac.zzw123app.top/docs/tools-workflows/channel-simulator/)
- Web control UI: [Web Config Console](https://openisac.zzw123app.top/docs/tools-workflows/web-config-console/)
- Recent updates: [Changelog](CHANGELOG.md)

## Radio hardware presets

- OmniCore SDR USB radio for BS and UE. [Monostatic BS](config/BS_OmniSDR.yaml) · [UE](config/UE_OmniSDR.yaml) · [Setup and RF ports](https://openisac.zzw123app.top/docs/tools-workflows/omnisdr/)
- XR1710G receive-only UE: [preset](config/UE_XR1710G.yaml), [setup and limitations](https://openisac.zzw123app.top/docs/tools-workflows/xr1710g-receiver/). Experimental; not recommended for formal experiments.

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/`, `include/` | Core C++ PHY, sensing, threading, and runtime logic |
| `config/` | Sample YAML presets for different roles, including X310/B210 examples that can be adapted to other USRPs |
| `scripts/` | Python frontends, web config console, and Linux performance helpers |
| `capture/` | Offline plotting helpers for saved sensing results |
| `docs/` | Static project site and architecture/signal-processing pages |

## What it is - and what it is not

### What OpenISAC is

- A minimal OFDM-based PHY for joint communication and sensing research
- Designed for prototyping, academic experiments, and rapid algorithm validation
- Focused on readability and modification speed rather than full-stack completeness

### What OpenISAC is not

- A standard-compliant implementation; it does not aim to match Wi-Fi or 5G NR
- A replacement for full-stack systems such as openwifi or OpenAirInterface
- A production-ready communications stack

### When to use it

- Prototyping new OFDM/ISAC algorithms
- Rapidly validating PHY, synchronization, or sensing ideas over the air
- Research setups where interoperability is not required

### When not to use it

- Building a Wi-Fi/NR-compatible system
- Requiring full MAC/stack behavior, interoperability, or certification-oriented behavior

## Citation & Attribution

If you use **OpenISAC** in your research, demonstrations, or commercial/promotional materials, please explicitly credit **Prof. Yong Zeng's Research Group, Southeast University (东南大学曾勇教授课题组)** with a link to our website (**[www.yzgroup.top](https://www.yzgroup.top)**) and cite our paper.

> Z. Zhou, C. Zhang, X. Xu, and Y. Zeng, "OpenISAC: An Open-Source Real-Time Experimentation Platform for OFDM-ISAC," *IEEE Internet of Things Journal*, vol. 13, no. 17, pp. 41254–41269, Sept. 1, 2026, doi: 10.1109/JIOT.2026.3710751.
>
> [[IEEE Xplore](https://doi.org/10.1109/JIOT.2026.3710751)] [[arXiv](https://arxiv.org/abs/2601.03535)]

```bibtex
@article{zhou2026openisac,
  title = {{OpenISAC}: An Open-Source Real-Time Experimentation Platform for {OFDM-ISAC}},
  author = {Zhou, Zhiwen and Zhang, Chaoyue and Xu, Xiaoli and Zeng, Yong},
  journal = {IEEE Internet of Things Journal},
  year = {2026},
  volume = {13},
  number = {17},
  pages = {41254--41269},
  month = sep,
  doi = {10.1109/JIOT.2026.3710751}
}
```

## License

OpenISAC is distributed under the [BSD 2-Clause License](LICENSE). Source redistributions must retain the copyright notice, license conditions, and disclaimer. Binary redistributions must reproduce them in the accompanying documentation or other materials.

The project's attribution policy requires third parties to retain the [group credit and website link](#citation--attribution) in promotional materials, media coverage, and documentation for products or systems that integrate OpenISAC.

## Authors

- Zhiwen Zhou (zhiwen_zhou@seu.edu.cn)
- Chaoyue Zhang (chaoyue_zhang@seu.edu.cn)
- Xiaoli Xu (Member, IEEE) (xiaolixu@seu.edu.cn)
- Yong Zeng (Fellow, IEEE) (yong_zeng@seu.edu.cn)

## Affiliation

<img src="docs/images/SEUlogo.png" height="80" alt="SEU Logo" style="border:none; box-shadow:none;"> &nbsp;&nbsp; <img src="docs/images/PML.png" height="80" alt="PML Logo" style="border:none; box-shadow:none;">

**Yong Zeng Group at the National Mobile Communications Research Laboratory, Southeast University and the Purple Mountain Laboratories**

## Community

- [Join our QQ Group](https://qm.qq.com/q/NIQRNGb0kY)
- [Bilibili Channel (Yong Zeng Group)](https://space.bilibili.com/627920129)
- WeChat Official Account:

  <img src="docs/images/WeChat.jpg" width="150" alt="WeChat QR Code">

## Paid Services and Companion Hardware

For users who need higher real-time processing performance or a more complete experimental setup, we also plan to offer:

- A CUDA-accelerated version of OpenISAC
- A USB-controlled OCXO for clock calibration and frequency control
- The SoftHertz phased-array controller for phased-array experiments and system integration

For inquiries about the GPU-accelerated version, hardware, system integration, or customization, please email [zhiwen_zhou@seu.edu.cn](mailto:zhiwen_zhou@seu.edu.cn) or [yong_zeng@seu.edu.cn](mailto:yong_zeng@seu.edu.cn), or contact us via WeChat at `wxid_9hvmm83maklc22`.
