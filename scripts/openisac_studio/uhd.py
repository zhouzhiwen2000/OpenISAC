"""Generate a private UHD configuration without modifying the source file."""

from __future__ import annotations

import configparser
import ipaddress
import re
from pathlib import Path
from io import StringIO

from .isolation import all_cpu_ids, parse_cpu_list_text


def render(data: dict, root: Path, bdf: str = ""):
    config = configparser.ConfigParser(interpolation=None, strict=False)
    target = root / "studio-uhd.conf"
    if target.is_file():
        config.read(target)
    else:
        config.read(["/etc/uhd/uhd.conf", Path.home() / ".config/uhd/uhd.conf"])
    mac = data.get("mac", "").lower()
    if not re.fullmatch(r"(?:[a-f0-9]{2}:){5}[a-f0-9]{2}", mac):
        raise ValueError("Invalid MAC")
    if "/" not in data["ipv4"]:
        raise ValueError("Enter the host IPv4 address with its subnet prefix, e.g. 192.168.10.1/24")
    ip = ipaddress.IPv4Interface(data["ipv4"])
    if data.get("addr"):
        peer = ipaddress.IPv4Address(data["addr"])
        if peer == ip.ip or peer not in ip.network:
            raise ValueError("UHD addr must be a different IPv4 address on the data port subnet")
    online = all_cpu_ids()
    main = int(data["main"])
    worker = int(data["worker"])
    if main == worker or not {main, worker} <= set(online):
        raise ValueError("Choose two distinct online CPUs")
    section = "dpdk_mac=" + mac
    for k in ("use_dpdk=1", section):
        if k not in config:
            config.add_section(k)
    global_opts = config["use_dpdk=1"]
    if bdf:
        if not re.fullmatch(r"[a-f0-9]{4}:[a-f0-9]{2}:[01][a-f0-9]\.[0-7]", bdf):
            raise ValueError("Invalid PCI address")
        # Each semicolon-separated device may carry its own comma-separated PMD options.
        allowlist = global_opts.get("dpdk_pci_allowlist", "").rstrip(";")
        if allowlist and bdf not in {item.partition(",")[0].strip().lower() for item in allowlist.split(";")}:
            global_opts["dpdk_pci_allowlist"] = allowlist + ";" + bdf
    cores = set(parse_cpu_list_text(global_opts.get("dpdk_corelist", ""), max_cpu=max(online)))
    cores.update([main, worker])
    for name in config.sections():
        if name.startswith("dpdk_mac=") and name != section and config.has_option(name, "dpdk_lcore"):
            cores.add(int(config[name]["dpdk_lcore"]))
    if not cores <= set(online):
        raise ValueError("UHD cores include offline CPUs")
    global_opts.pop("dpdk_master_lcore", None)
    global_opts.pop("dpdk_coremap", None)
    global_opts.pop("dpdk_core_mask", None)
    global_opts.pop("dpdk_coremask", None)
    global_opts["dpdk_corelist"] = ",".join(map(str, sorted(cores)))
    global_opts["dpdk_main_lcore"] = str(main)
    mbufs = int(data["mbufs"])
    descriptors = int(data["descriptors"])
    if not 1 <= mbufs <= 16777216:
        raise ValueError("Invalid mbuf count")
    if not 1 <= descriptors <= 32768 or descriptors & (descriptors - 1):
        raise ValueError("Descriptor count must be a power of two up to 32768")
    global_opts["dpdk_num_mbufs"] = str(mbufs)
    # UHD reads ring depth from the MAC-specific section.
    config[section]["dpdk_num_desc"] = str(descriptors)
    config[section]["dpdk_lcore"] = str(worker)
    config[section]["dpdk_ipv4"] = str(ip)
    buf = StringIO()
    config.write(buf, space_around_delimiters=False)
    return target, buf.getvalue()
