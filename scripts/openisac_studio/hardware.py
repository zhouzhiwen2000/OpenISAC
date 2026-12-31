"""Read-only Linux inventory. Also runs standalone over stdin for offline inspection."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def read(path: Path) -> str | None:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return None


def number(value):
    return int(value) if value and value.isdecimal() else None


def cpus(value):
    """Preserve the distinction between missing and explicitly empty sets."""
    if value is None:
        return None
    result = set()
    for token in value.split(",") if value else []:
        if not re.fullmatch(r"\d+(-\d+)?", token):
            return None
        ids = list(map(int, token.split("-")))
        result.update(range(ids[0], ids[-1] + 1))
    return sorted(result)


def bitmap(value):
    if not value:
        return None
    mask = 0
    for part in value.split(","):
        mask = (mask << 32) | int(part or "0", 16)
    return [i for i in range(mask.bit_length()) if mask & (1 << i)]


def command(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, timeout=4, text=True)
    except (OSError, subprocess.SubprocessError):
        return ""


def hwloc(xml):
    """Use OS indexes throughout. Never infer hybrid classes from clock speeds."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return {}
    result = {}
    for obj in root.iter("object"):
        field = {"Core": "core", "Package": "socket", "NUMANode": "numa"}.get(obj.get("type"))
        idx = number(obj.get("os_index"))
        if field and idx is not None:
            for cpu in bitmap(obj.get("cpuset")) or []:
                result.setdefault(cpu, {})[field] = idx
    kinds = root.findall("cpukind")
    for kind in kinds:
        info = {item.get("name"): item.get("value") for item in kind.findall("info")}
        label = info.get("CoreType") or ("Uniform" if len(kinds) == 1 else None)
        for cpu in bitmap(kind.get("cpuset")) or []:
            result.setdefault(cpu, {})["kind"] = label
    return result


def core_classes(root, rows):
    """Classify hybrid cores independently of affinity and isolation policy."""
    pmu = root / "sys/bus/event_source/devices"
    by_id = {}
    for name, label in (("cpu_core", "performance"), ("cpu_atom", "efficiency")):
        for i in cpus(read(pmu / name / "cpus")) or []:
            by_id[i] = label if i not in by_id else None
    kinds = {
        "IntelCore": "performance",
        "P-Core": "performance",
        "IntelAtom": "efficiency",
        "E-Core": "efficiency",
    }
    packages = {}
    for c in rows:
        c["core_class"] = None
        if c["online"] and c["socket"] is not None:
            packages.setdefault(c["socket"], []).append(c)
    for group in packages.values():
        # Keep raw hwloc kinds for the planner. Only label a package when
        # all online CPUs are identified and both classes are present.
        labels = {}
        for c in group:
            i = c["id"]
            kind = kinds.get(c["kind"])
            label = by_id.get(i, kind)
            labels[i] = None if kind and label != kind else label
        if any(c["id"] in by_id or c["kind"] in kinds for c in group):
            if set(labels.values()) == {"performance", "efficiency"} and all(
                labels.get(s, labels[c["id"]]) == labels[c["id"]] for c in group for s in c["siblings"] or []
            ):
                for c in group:
                    c["core_class"] = labels[c["id"]]
            continue
        # AMD compact cores expose a distinct performance ceiling. Require
        # two widely separated tiers and homogeneous L3 groups, not boost
        # frequency differences or per-core preferred-core rankings.
        perf = {
            c["id"]: number(
                read(root / f"sys/devices/system/cpu/cpu{c['id']}/cpufreq/amd_pstate_highest_perf")
            )
            for c in group
        }
        levels = set(perf.values())
        if len(levels) != 2 or not all(levels) or max(levels) < min(levels) * 1.25:
            continue

        def same_tier(c):
            shared = next((k["shared"] for k in c["caches"] if k["level"] == 3), None)
            return shared and all(perf.get(i) == perf[c["id"]] for i in shared if i in perf)

        if all(same_tier(c) for c in group):
            for c in group:
                c["core_class"] = "performance" if perf[c["id"]] == max(levels) else "compact"


def processors(root, topology):
    base = root / "sys/devices/system/cpu"
    online = cpus(read(base / "online"))
    present = cpus(read(base / "present"))
    if present is None:
        present = sorted(int(p.name[3:]) for p in base.glob("cpu[0-9]*") if p.name[3:].isdigit())
    match = re.search(r"^Cpus_allowed_list:\s*(.*)$", read(root / "proc/self/status") or "", re.M)
    allowed = cpus(match[1]) if match else None
    isolated = cpus(read(base / "isolated"))
    rows = []
    for i in present:
        p = base / f"cpu{i}"
        topo = p / "topology"
        hw = topology.get(i, {})
        caches = []
        for c in sorted(p.glob("cache/index*")):
            caches.append(
                dict(
                    level=number(read(c / "level")),
                    kind=read(c / "type"),
                    size=read(c / "size"),
                    shared=cpus(read(c / "shared_cpu_list")),
                )
            )
        node = next(p.glob("node[0-9]*"), None)
        freq = p / "cpufreq"
        rows.append(
            dict(
                id=i,
                online=i in online if online is not None else None,
                allowed=i in allowed if allowed is not None else None,
                isolated=i in isolated if isolated is not None else None,
                socket=hw.get("socket", number(read(topo / "physical_package_id"))),
                core=hw.get("core", number(read(topo / "core_id"))),
                numa=hw.get("numa", number(node.name[4:]) if node else None),
                kind=hw.get("kind"),
                siblings=cpus(read(topo / "thread_siblings_list")),
                caches=caches,
                governor=read(freq / "scaling_governor"),
                khz=[number(read(freq / f"scaling_{key}_freq")) for key in ("min", "cur", "max")],
            )
        )
    core_classes(root, rows)
    return rows


def interrupts(text):
    lines = (text or "").splitlines()
    if not lines:
        return {}
    ids = [int(s[3:]) for s in lines[0].split() if re.fullmatch("CPU[0-9]+", s)]
    rows = {}
    for line in lines[1:]:
        key, _, values = line.partition(":")
        irq = number(key.strip())
        fields = values.split()
        if (
            irq is None
            or not ids
            or len(fields) < len(ids)
            or not all(x.isdecimal() for x in fields[: len(ids)])
        ):
            continue
        rows[irq] = (" ".join(fields[len(ids) :]), dict(zip(ids, map(int, fields))))
    return rows


def irq_rows(root, first, last):
    rows = []
    for irq, (name, counts) in last.items():
        before = first.get(irq)
        delta = None
        if before and before[0] == name and counts.keys() == before[1].keys():
            changes = {i: v - before[1][i] for i, v in counts.items()}
            if min(changes.values()) >= 0:
                delta = {i: v for i, v in changes.items() if v}
        p = root / f"proc/irq/{irq}"
        debug = read(root / f"sys/kernel/debug/irq/irqs/{irq}")
        flags = [
            s for s in ("IRQD_AFFINITY_MANAGED", "IRQD_PER_CPU", "IRQD_NO_BALANCING") if debug and s in debug
        ]
        rows.append(
            dict(
                irq=irq,
                name=name,
                allowed=cpus(read(p / "smp_affinity_list")),
                effective=cpus(read(p / "effective_affinity_list")),
                delta=delta,
                flags=flags or None,
            )
        )
    return rows


def link_name(path):
    try:
        return path.readlink().name
    except OSError:
        return None


def devices(root, addresses):
    pci = []
    ports = []
    for p in sorted((root / "sys/bus/pci/devices").glob("*")):
        kind = {"0x02": "NIC", "0x03": "GPU"}.get((read(p / "class") or "")[:4])
        if kind:
            pci.append(
                dict(
                    bdf=p.name,
                    kind=kind,
                    ports=sorted(net.name for net in (p / "net").glob("*")),
                    driver=link_name(p / "driver"),
                    numa=number(read(p / "numa_node")),
                    local=cpus(read(p / "local_cpulist")),
                    vendor=read(p / "vendor"),
                    device=read(p / "device"),
                    iommu=link_name(p / "iommu_group"),
                    irqs=sorted(int(x.name) for x in (p / "msi_irqs").glob("*") if x.name.isdecimal()),
                )
            )
    for p in sorted((root / "sys/class/net").glob("*")):
        d = p / "device"
        bdf = next(
            (
                x.name
                for x in (d.resolve(), *d.resolve().parents)
                if re.fullmatch(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]", x.name)
            ),
            None,
        )
        ports.append(
            dict(
                options=nic_options(p.name) if root == Path("/") and bdf and shutil.which("ethtool") else {},
                name=p.name,
                bdf=bdf,
                driver=link_name(d / "driver"),
                mac=read(p / "address"),
                ip=addresses.get(p.name),
                state=read(p / "operstate"),
                speed=number(read(p / "speed")),
                mtu=number(read(p / "mtu")),
                queues=[len(list((p / "queues").glob(k + "-*"))) for k in ("rx", "tx")],
                counters={
                    k: number(read(p / "statistics" / k))
                    for k in ("rx_bytes", "tx_bytes", "rx_dropped", "tx_dropped", "rx_errors", "tx_errors")
                },
            )
        )
    return pci, ports


def nic_options(name):
    rings = command("ethtool", "-g", name).split("Current hardware settings:")[-1]
    values = dict(re.findall(r"^(RX|TX):\s+(\d+)", rings, re.M))
    rss = command("ethtool", "-x", name)
    counts = {}
    for line in rss.splitlines():
        if re.match(r"^\s*\d+:", line):
            for q in line.partition(":")[2].split():
                if q.isdigit():
                    counts[q] = counts.get(q, 0) + 1
    channels = command("ethtool", "-l", name).split("Current hardware settings:")[-1]
    combined = re.search(r"^Combined:\s*(\d+)", channels, re.M | re.I)
    return dict(
        ring=[number(values.get(k)) for k in ("RX", "TX")],
        rss=counts or None,
        combined=int(combined[1]) if combined else None,
    )


def uhd_settings(path):
    settings = {}
    section = None
    for line in (read(path) or "").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line[1:-1] if re.fullmatch(r"\[(use_dpdk=1|dpdk_mac=[a-fA-F0-9:]+)\]", line) else None
        key, _, value = line.partition("=")
        if section and key.strip() in {
            "dpdk_corelist",
            "dpdk_core_mask",
            "dpdk_main_lcore",
            "dpdk_lcore",
            "dpdk_ipv4",
            "dpdk_num_mbufs",
            "dpdk_num_desc",
            "dpdk_mbuf_cache_size",
            "dpdk_mtu",
            "dpdk_pci_allowlist",
        }:
            settings.setdefault(section, {})[key.strip()] = value.strip()
    return settings


def scheduling(root):
    policies = list((root / "sys/devices/system/cpu/cpufreq").glob("policy[0-9]*"))
    governors = {read(p / "scaling_governor") for p in policies}
    choices = [set((read(p / "scaling_available_governors") or "").split()) for p in policies]
    kernel = root / "proc/sys/kernel"
    return dict(
        governor=sorted(governors - {None}),
        available=sorted(set.intersection(*choices)) if choices else [],
        rt_runtime=read(kernel / "sched_rt_runtime_us"),
        sched_rr=read(kernel / "sched_rr_timeslice_ms"),
    )


def network_settings(root):
    service = None
    if root == Path("/"):
        try:
            service = (
                subprocess.run(
                    ["systemctl", "is-active", "irqbalance.service"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                ).stdout.strip()
                or None
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return dict(
        irqbalance=service,
        uhd=uhd_settings(root / "etc/uhd/uhd.conf"),
        hugepages=dict(
            re.findall(
                r"^(HugePages_Total|HugePages_Free|Hugepagesize):\s+(\d+)",
                read(root / "proc/meminfo") or "",
                re.M,
            )
        ),
        buffers={
            k: number(read(root / "proc/sys/net/core" / k))
            for k in ("rmem_max", "wmem_max", "rmem_default", "wmem_default", "netdev_max_backlog")
        },
    )


def snapshot(root=Path("/"), interval=0.25):
    topology = {}
    addresses = {}
    cidrs = {}
    if root == Path("/"):
        tool = shutil.which("lstopo-no-graphics") or shutil.which("lstopo")
        if tool:
            topology = hwloc(command(tool, "--whole-system", "--of", "xml", "-"))
        try:
            for iface in json.loads(command("ip", "-j", "address", "show") or "[]"):
                cidrs[iface["ifname"]] = [
                    f"{x['local']}/{x['prefixlen']}"
                    for x in iface.get("addr_info", [])
                    if x.get("family") == "inet" and "local" in x and "prefixlen" in x
                ]
                addresses[iface["ifname"]] = [x["local"] for x in iface.get("addr_info", []) if "local" in x]
        except (ValueError, KeyError):
            pass
    cpu = root / "sys/devices/system/cpu"
    proc = root / "proc"
    groups = {}
    for name in ("system.slice", "user.slice", "init.scope", "rt-workload.slice"):
        group = root / "sys/fs/cgroup" / ("rt.slice" if name == "rt-workload.slice" else "") / name
        groups[name] = dict(
            configured=cpus(read(group / "cpuset.cpus")),
            effective=cpus(read(group / "cpuset.cpus.effective")),
        )
    # Only expose CPU-specific boot parameters.
    boot = [
        v
        for v in (read(proc / "cmdline") or "").split()
        if v.partition("=")[0] in {"isolcpus", "nohz_full", "rcu_nocbs"}
    ]
    pci, ports = devices(root, addresses)
    first = interrupts(read(proc / "interrupts"))
    start = time.monotonic()
    time.sleep(interval)
    last = interrupts(read(proc / "interrupts"))
    elapsed = time.monotonic() - start
    for port in ports:
        port["ipv4_cidrs"] = cidrs.get(port["name"], [])
        stats = root / "sys/class/net" / port["name"] / "statistics"
        for key, old in port["counters"].items():
            new = number(read(stats / key))
            port.setdefault("rates", {})[key] = (
                (new - old) / elapsed if old is not None and new is not None and new >= old else None
            )
    return dict(
        ok=True,
        source="hwloc + Linux" if topology else "Linux",
        cpus=processors(root, topology),
        network=network_settings(root),
        scheduling=scheduling(root),
        groups=groups,
        boot=boot,
        nohz=cpus(read(cpu / "nohz_full")),
        default_irq=bitmap(read(proc / "irq/default_smp_affinity")),
        irqs=irq_rows(root, first, last),
        interval=elapsed,
        pci=pci,
        ports=ports,
    )


if __name__ == "__main__":
    print(json.dumps(snapshot()))
