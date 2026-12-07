<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_light.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/logo.svg">
    <img src="docs/images/logo.svg" alt="OpenISAC Logo" width="400">
  </picture>
</p>

# OpenISAC

[![课题组官网：www.yzgroup.top](https://img.shields.io/badge/Official_Group_Website-www.yzgroup.top-00695C)](https://www.yzgroup.top)

**OpenISAC 由东南大学曾勇教授课题组（Prof. Yong Zeng's Research Group, Southeast University）开发。**<br>
课题组官网：**[www.yzgroup.top](https://www.yzgroup.top)**

[English Version](README.md) | [更新日志](CHANGELOG.md)

OpenISAC 是一个面向实时实验的 OFDM 通信感知一体化（ISAC）平台，重点服务于学术研究和 PHY 层快速迭代。

它试图填补“纯仿真代码”和“完整标准协议栈”之间的空档：既尽量保持代码简洁、容易修改，又能基于 USRP 直接开展空口实验。

如果你的目标是用一个足够轻量、易读、可快速改造的系统，把算法思路尽快跑到 OTA 实验里，这个仓库适合你；如果你需要 Wi-Fi/5G NR 互操作性或生产级协议栈，它并不适合。

## 项目亮点

- 支持实时 OFDM 通信，以及单站和双站感知
- 上下行载荷支持 BPSK、QPSK、8PSK、16QAM、32QAM 和 64QAM，可通过 YAML 或网页配置编辑器选择
- 短 LDPC 支持 1/2（默认）、2/3、3/4 三种码率。上下行还可选择 16,200 位长 LDPC，并按需启用载荷 BCH 纠错和 CRC-24 检错。
- 支持双站实验所需的空口同步机制
- 可选的 [LoS 相位参考](https://openisac.zzw123app.top/zh-cn/docs/reference/ue-yaml/#los-相位参考) 可改善较差时钟下的感知表现；要求收发机之间有 LoS 且两者相对静止（YAML 配置开关，重启生效）。
- 后端采用 C++ 实时链路，前端提供 Python 可视化与工具脚本
- Docker 部署共享宿主机网络并使用 UHD 4.11；配置中的 USRP 默认使用 UHD 对应设备的镜像更新流程，MPM 版本不匹配时显示终端警告
- 基于 YAML 的运行时配置，仓库内提供 X310/B210 样例，也可扩展到其他 UHD 支持的 USRP
- 自带 CPU 隔离、绘图分析、网页配置与进程控制工具

## 一眼看懂

| 组件 | 主要入口 | 作用 |
| :--- | :--- | :--- |
| BS 后端 | `BS`、`config/BS_*.yaml` | 发送 OFDM 帧、接收业务 UDP，并输出单站感知结果 |
| UE 后端 | `UE`、`config/UE_*.yaml` | 接收解调 OFDM 帧、输出业务数据，并运行双站感知 |
| 前端工具 | `scripts/plot_*.py`、`scripts/config_web_editor.py` | 显示感知/信道结果，并编辑运行时配置 |

## 快速导航

- [贡献者环境、代码风格和检查命令](CONTRIBUTING.md)
- 文档站点：[英文手册](https://openisac.zzw123app.top/docs/) 和 [中文手册](https://openisac.zzw123app.top/zh-cn/docs/)
- 环境准备与安装：[硬件准备](https://openisac.zzw123app.top/zh-cn/docs/getting-started/hardware/)、[软件安装](https://openisac.zzw123app.top/zh-cn/docs/getting-started/installation/)、[编译](https://openisac.zzw123app.top/zh-cn/docs/getting-started/build/)
- [Docker 部署](https://openisac.zzw123app.top/zh-cn/docs/getting-started/docker/)
- 先跑起来：[首次 OTA 运行](https://openisac.zzw123app.top/zh-cn/docs/getting-started/first-ota-run/)
- 运行参数说明：[BS YAML 参考](https://openisac.zzw123app.top/zh-cn/docs/reference/bs-yaml/) 和 [UE YAML 参考](https://openisac.zzw123app.top/zh-cn/docs/reference/ue-yaml/)
- 无 USRP 仿真：[信道仿真器](https://openisac.zzw123app.top/zh-cn/docs/tools-workflows/channel-simulator/)
- 网页控制台：[Web Config Console](https://openisac.zzw123app.top/zh-cn/docs/tools-workflows/web-config-console/)
- 最近更新：[更新日志](CHANGELOG.md)

## 无线设备预设

- OmniCore SDR USB 收发后端可用于 BS 和 UE。[单站感知 BS](config/BS_OmniSDR.yaml) · [UE](config/UE_OmniSDR.yaml) · [接入与射频端口](https://openisac.zzw123app.top/zh-cn/docs/tools-workflows/omnisdr/)
- XR1710G 纯接收 UE：[配置预设](config/UE_XR1710G.yaml)、[接入说明与限制](https://openisac.zzw123app.top/zh-cn/docs/tools-workflows/xr1710g-receiver/)。目前处于测试阶段，不建议用于正式实验。

## 仓库结构

| 路径 | 说明 |
| :--- | :--- |
| `src/`、`include/` | 核心 C++ PHY、感知、线程与运行时逻辑 |
| `config/` | 不同角色的 YAML 样例配置，内含 X310/B210 示例，也可作为其他 USRP 的起点 |
| `scripts/` | Python 前端、网页配置控制台、Linux 性能调优脚本 |
| `capture/` | 离线感知结果绘图工具 |
| `docs/` | 项目静态站点，以及架构/信号处理说明页 |

## 它是什么，又不是什么？

### OpenISAC 是什么？

- 一个面向通信感知一体化研究的极简 OFDM PHY
- 适合原型验证、学术实验与快速算法迭代
- 更强调代码可读性、易改性和实验效率，而不是全栈完备性

### OpenISAC 不是什么？

- 不是标准兼容实现，不以 Wi-Fi 或 5G NR 兼容为目标
- 不是 openwifi、OpenAirInterface 这类全栈系统的替代品
- 不是生产级通信协议栈

### 何时使用它

- 快速验证新的 OFDM/ISAC 算法
- 将同步、感知或 PHY 思路尽快跑到空口实验
- 不要求互操作性的科研环境

### 何时不使用它

- 需要构建兼容 Wi-Fi/NR 的系统
- 需要完整 MAC/协议栈、互操作性或面向认证的行为

## 引用与署名

在科研、演示、商业或宣传材料中使用 **OpenISAC** 时，请注明开发团队为 **东南大学曾勇教授课题组（Prof. Yong Zeng's Research Group, Southeast University）**，附上课题组官网链接 **[www.yzgroup.top](https://www.yzgroup.top)**，并引用以下论文。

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

## 许可证

OpenISAC 采用 [BSD 2-Clause 许可证](LICENSE)。再分发源代码时，必须保留原版权声明、许可条件和免责声明。再分发二进制文件时，必须在随附文档或其他材料中载明上述内容。

按本项目的署名规范，第三方必须在宣传材料、媒体报道以及集成 OpenISAC 的产品或系统文档中保留[课题组署名和官网链接](#引用与署名)。

## 作者

- 周智文 (zhiwen_zhou@seu.edu.cn)
- 张超越 (chaoyue_zhang@seu.edu.cn)
- 徐晓莉 (Member, IEEE) (xiaolixu@seu.edu.cn)
- 曾勇 (Fellow, IEEE) (yong_zeng@seu.edu.cn)

## 所属机构

<img src="docs/images/SEUlogo.png" height="80" alt="SEU Logo" style="border:none; box-shadow:none;"> &nbsp;&nbsp; <img src="docs/images/PML.png" height="80" alt="PML Logo" style="border:none; box-shadow:none;">

**东南大学移动通信全国重点实验室 & 紫金山实验室 曾勇课题组**

## 社区

- [加入我们的 QQ 群](https://qm.qq.com/q/NIQRNGb0kY)
- [Bilibili 频道 (曾勇课题组)](https://space.bilibili.com/627920129)
- 微信公众号:

  <img src="docs/images/WeChat.jpg" width="150" alt="WeChat QR Code">

## 付费服务与配套硬件

如需更高的实时处理性能或更完整的实验系统，我们还计划提供：

- OpenISAC CUDA 加速版本
- USB Controlled OCXO，用于时钟校准与频率控制
- 软赫（SoftHertz）相控阵控制板，用于相控阵实验与系统集成

如需了解GPU加速版本、硬件、系统集成或定制服务，请发送邮件至 [zhiwen_zhou@seu.edu.cn](mailto:zhiwen_zhou@seu.edu.cn) 或 [yong_zeng@seu.edu.cn](mailto:yong_zeng@seu.edu.cn)，或通过微信 `wxid_9hvmm83maklc22` 联系。
