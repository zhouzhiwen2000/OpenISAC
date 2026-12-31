"""Bounded, host-local tuning operations. Run separately from the HTTP service."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import socketserver
import struct
import subprocess
import time
from pathlib import Path

STATE = Path("/var/lib/openisac-studio")
SOCKET = Path("/run/openisac-studio/control.sock")
GRUB = Path("/etc/default/grub.d/zz-openisac-studio.cfg")
PCI = Path("/sys/bus/pci/devices")
CPU = Path("/sys/devices/system/cpu")
SLICES = ("user.slice", "system.slice", "init.scope", "rt-workload.slice")
SYSCTL = {
    "rmem_max": "net/core/rmem_max",
    "wmem_max": "net/core/wmem_max",
    "netdev_max_backlog": "net/core/netdev_max_backlog",
    "rt_runtime": "kernel/sched_rt_runtime_us",
    "hugepages": "vm/nr_hugepages",
    "sched_rr": "kernel/sched_rr_timeslice_ms",
}


def run(*args):
    env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C"}
    if args[0] == "update-grub":
        locale = Path("/etc/default/locale")
        if locale.exists():
            m = re.search(r'^LANG="?([A-Za-z0-9_.@-]+)"?$', read(locale), re.M)
            if m:
                env.update(LANG=m[1], LC_ALL=m[1])
    r = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=90,
        env=env,
    )
    if r.returncode:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip() or args[0])
    return r.stdout.strip()


def read(path):
    return path.read_text().strip()


def put(path, value):
    with path.open("w") as f:
        f.write(str(value) + "\n")


def expand(spec):
    result = set()
    for token in spec.replace(" ", ",").split(","):
        if not token:
            continue
        if not re.fullmatch(r"\d{1,5}(-\d{1,5})?", token):
            raise ValueError("Invalid CPU list")
        ids = list(map(int, token.split("-")))
        if ids[-1] < ids[0]:
            raise ValueError("Reversed range")
        result.update(range(ids[0], ids[-1] + 1))
    return sorted(result)


def cpulist(spec):
    ids = expand(spec)
    if not ids or not set(ids) <= set(expand(read(CPU / "online"))):
        raise ValueError("Select online CPUs")
    return ",".join(map(str, ids))


def protect_port(bdf, peer=None):
    if not re.fullmatch(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]", bdf):
        raise ValueError("Select a PCI network device")
    device = PCI / bdf
    if not read(device / "class").startswith("0x02"):
        raise ValueError("Not a network device")
    names = [p.name for p in (device / "net").glob("*")]
    protected = {r.get("dev") for r in json.loads(run("ip", "-j", "route", "show", "default"))}
    if peer and peer not in ("127.0.0.1", "::1", "testclient"):
        import ipaddress

        ipaddress.ip_address(peer)
        protected.update(r.get("dev") for r in json.loads(run("ip", "-j", "route", "get", peer)))
    for name in names:
        net = Path("/sys/class/net") / name
        if name in protected or (net / "master").exists() or any(net.glob("upper_*")):
            raise ValueError(f"Protected network interface: {name}")
    if len(names) != 1:
        raise ValueError("Select a single kernel network port")
    return names[0]


def affinity(bdf):
    rows = {}
    lines = Path("/proc/interrupts").read_text().splitlines()
    for line in lines:
        irq, _, rest = line.partition(":")
        irq = irq.strip()
        if not irq.isdigit() or not (PCI / bdf / "msi_irqs" / irq).exists():
            continue
        label = rest.split()[-1]
        if not re.search(r"(?:TxRx|rx|tx|comp)[-_]?\d+", label, re.I):
            continue
        if label in rows:
            raise ValueError("IRQ names are ambiguous")
        rows[label] = Path("/proc/irq") / irq / "smp_affinity_list"
    if not rows:
        raise ValueError("No identifiable queue IRQs")
    return rows


def driver(bdf):
    return (PCI / bdf / "driver").resolve(strict=True).name


def switch_driver(bdf, target):
    dev = PCI / bdf
    if target not in {"vfio-pci", "igc", "ixgbe", "i40e", "ice", "e1000e", "r8169", "mlx5_core"}:
        raise ValueError("Unsupported driver")
    if not Path("/sys/bus/pci/drivers", target).exists():
        run("modprobe", target)
    original = read(dev / "driver_override")
    try:
        put(dev / "driver_override", target)
        if (dev / "driver").exists():
            put(dev / "driver/unbind", bdf)
        put(Path("/sys/bus/pci/drivers_probe"), bdf)
        if target != "vfio-pci":
            for _ in range(40):
                if any((dev / "net").glob("*")):
                    break
                time.sleep(0.05)
            run("udevadm", "settle", "--timeout=5")
    finally:
        put(dev / "driver_override", "" if original == "(null)" else original)


def current(key, bdf, iface):
    if key in SYSCTL:
        return int(read(Path("/proc/sys") / SYSCTL[key]))
    if key in SLICES:
        return expand(run("systemctl", "show", key, "-p", "AllowedCPUs", "--value"))
    if key == "irqbalance":
        return run("systemctl", "show", "irqbalance.service", "-p", "ActiveState", "--value")
    if key == "governor":
        return {p.name: read(p / "scaling_governor") for p in (CPU / "cpufreq").glob("policy[0-9]*")}
    if key == "irq":
        return {name: expand(read(path)) for name, path in affinity(bdf).items()}
    if key == "driver":
        return driver(bdf)
    if key == "mtu":
        return int(read(Path("/sys/class/net") / iface / "mtu"))
    if key in ("combined", "rx", "tx"):
        text = run("ethtool", "-l" if key == "combined" else "-g", iface).split("Current hardware settings:")[
            -1
        ]
        m = re.search(r"^" + key + r":\s*(\d+)", text, re.M | re.I)
        if not m:
            raise ValueError(f"Unsupported {key}")
        return int(m[1])
    raise ValueError(f"Unknown setting {key}")


def set_value(key, value, bdf, iface):
    if key in SYSCTL:
        put(Path("/proc/sys") / SYSCTL[key], value)
    elif key in SLICES:
        run("systemctl", "set-property", "--runtime", key, "AllowedCPUs=" + ",".join(map(str, value)))
    elif key == "irqbalance":
        run("systemctl", "start" if value == "active" else "stop", "irqbalance.service")
    elif key == "governor":
        for policy, gov in value.items():
            put(CPU / "cpufreq" / policy / "scaling_governor", gov)
    elif key == "irq":
        paths = affinity(bdf)
        if value.keys() != paths.keys():
            raise RuntimeError("Queue identity changed")
        for name, ids in value.items():
            if expand(read(paths[name])) != ids:
                put(paths[name], ",".join(map(str, ids)))
    elif key == "driver":
        switch_driver(bdf, value)
    elif key == "mtu":
        run("ip", "link", "set", "dev", iface, "mtu", str(value))
    elif key == "combined":
        run("ethtool", "-L", iface, "combined", str(value))
    elif key in ("rx", "tx"):
        run("ethtool", "-G", iface, key, str(value))


def prepare(request):
    patch = request["values"]
    bdf = request.get("bdf", "")
    port = any(k in patch for k in ("irq", "combined", "rx", "tx", "mtu", "driver"))
    iface = protect_port(bdf, request.get("peer")) if port else ""
    changes = []
    network = {}
    if "driver" in patch and len(patch) > 1:
        raise ValueError("Change drivers separately")
    if "combined" in patch and "irq" not in patch:
        raise ValueError("Select IRQ CPUs for the new queues")
    for key in sorted(patch, key=lambda k: {"irqbalance": -1, "combined": 1, "irq": 2}.get(k, 0)):
        before = current(key, bdf, iface)
        raw = patch[key]
        if key in SLICES:
            target = expand(cpulist(raw))
        elif key == "irqbalance":
            if before not in {"active", "inactive"} or raw not in {"active", "inactive"}:
                raise ValueError("Invalid irqbalance state")
            target = raw
        elif key == "governor":
            if not before or any(
                raw not in read(CPU / "cpufreq" / name / "scaling_available_governors").split()
                for name in before
            ):
                raise ValueError("Unsupported CPU governor")
            target = dict.fromkeys(before, raw)
        elif key == "irq":
            target = expand(cpulist(raw))
        elif key == "driver":
            if before == "mlx5_core":
                raise ValueError("mlx5 uses the kernel driver for DPDK")
            if raw != "vfio-pci" or before not in {"igc", "ixgbe", "i40e", "ice", "e1000e", "r8169"}:
                raise ValueError("Unsupported driver transition")
            if len(list((PCI / bdf / "iommu_group/devices").glob("*"))) != 1:
                raise ValueError("VFIO requires a dedicated IOMMU group")
            info = json.loads(run("ip", "-j", "address", "show", "dev", iface))[0]
            if "LOWER_UP" in info["flags"] or info.get("addr_info"):
                raise ValueError("VFIO requires an idle, unaddressed port without carrier")
            network = {"up": "UP" in info["flags"], "mac": info["address"], "mtu": info["mtu"]}
            for setting in ("combined", "rx", "tx", "irq"):
                try:
                    network[setting] = current(setting, bdf, iface)
                except (RuntimeError, OSError, ValueError):
                    pass
            target = raw
        else:
            target = int(raw)
            bounds = {
                "hugepages": (0, 1048576),
                "mtu": (576, 9700),
                "combined": (1, 512),
                "rt_runtime": (-1, 1000000),
                "sched_rr": (1, 1000),
                "rx": (1, 65536),
                "tx": (1, 65536),
            }
            lo, hi = bounds.get(key, (1, 2147483647))
            if not lo <= target <= hi or (key == "rt_runtime" and target == 0):
                raise ValueError(f"Invalid {key}")
        if target != before:
            changes.append(dict(key=key, before=before, target=target))
    return dict(bdf=bdf, iface=iface, changes=changes, network=network)


def persist(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def restore_port(bdf, iface, original):
    if not (PCI / bdf / "net" / iface).exists():
        raise RuntimeError("Original interface name not restored")
    p = Path("/sys/class/net") / iface
    if read(p / "address") != original["mac"]:
        raise RuntimeError("Original MAC not restored")
    for key in ("mtu", "combined", "rx", "tx"):
        if key in original and current(key, bdf, iface) != original[key]:
            set_value(key, original[key], bdf, iface)
    is_up = bool(int(read(p / "flags"), 16) & 1)
    if is_up != original["up"]:
        run("ip", "link", "set", "dev", iface, "up" if original["up"] else "down")
    if original["up"] and "irq" in original:
        set_value("irq", original["irq"], bdf, iface)
    for key in ("mtu", "combined", "rx", "tx", "irq"):
        if key in original and current(key, bdf, iface) != original[key]:
            raise RuntimeError(f"{key} not restored")


def history(path):
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    # A single record is also the original on-disk format.
    return data if isinstance(data, list) else [data]


def save_history(path, records):
    if records:
        persist(path, records[0] if len(records) == 1 else records)
    else:
        path.unlink()


def driver_backups(records):
    return {r["bdf"]: r for r in records if [c["key"] for c in r["changes"]] == ["driver"]}


def baselines(records):
    """Keep the first observed value per host setting or per PCI port, across repeated edits."""
    groups = {}
    for record in records:
        for change in record["changes"]:
            key = change["key"]
            if key == "driver":
                continue
            port = key in {"irq", "combined", "mtu", "rx", "tx"}
            bdf = record["bdf"] if port else ""
            group = groups.setdefault(bdf, dict(bdf=bdf, iface=record["iface"] if port else "", changes=[]))
            if not any(c["key"] == key for c in group["changes"]):
                group["changes"].append(dict(key=key, before=change["before"]))
    # Restore port queues and affinity before the host-wide irqbalance service.
    return sorted(groups.values(), key=lambda group: not group["bdf"])


def revision(path):
    return (
        f"{path.stat().st_mtime_ns}:{hashlib.sha256(path.read_bytes()).hexdigest()}"
        if path.exists()
        else None
    )


def restore_defaults(path, request):
    records = history(path)
    defaults = baselines(records)
    if not defaults or request.get("expected") != revision(path):
        raise ValueError("Refresh system settings and confirm the defaults again.")
    drivers = list(driver_backups(records).values())
    failed = []
    for record in defaults:
        if record["bdf"]:
            try:
                if protect_port(record["bdf"], request.get("peer")) != record["iface"]:
                    raise ValueError("Port name changed")
            except (ValueError, OSError, RuntimeError) as exc:
                failed.append(f"{record['iface']}: {exc}")
                continue
        failed.extend(restore_record(record))
    if not failed:
        save_history(path, drivers)
    return {"restored": not failed, "failed": failed}


def restore(path, index=-1):
    records = history(path)
    failed = restore_record(records[index])
    if not failed:
        records.pop(index)
        save_history(path, records)
    return {"restored": not failed, "failed": failed}


def restore_record(record):
    bdf, iface = record["bdf"], record["iface"]
    failed = []
    # Queue count must be restored before matching the original IRQ labels.
    for change in sorted(
        reversed(record["changes"]), key=lambda c: {"irq": 1, "irqbalance": 2}.get(c["key"], 0)
    ):
        key = change["key"]
        try:
            if key == "driver" and not (PCI / bdf / "driver").exists():
                switch_driver(bdf, change["before"])
            if current(key, bdf, iface) != change["before"]:
                set_value(key, change["before"], bdf, iface)
            if current(key, bdf, iface) != change["before"]:
                raise RuntimeError("readback mismatch")
            if key == "driver":
                restore_port(bdf, iface, record["network"])
        except Exception as e:
            failed.append(f"{key}: {e}")
    return failed


def apply(plan, path):
    bdf, iface = plan["bdf"], plan["iface"]
    if not plan["changes"]:
        return plan
    # Journal this batch separately until readback succeeds so rollback cannot undo earlier edits.
    records = [*history(path), plan]
    save_history(path, records)
    try:
        for change in plan["changes"]:
            key = change["key"]
            target = change["target"]
            if key == "irq":
                ids = target
                target = {name: [ids[i % len(ids)]] for i, name in enumerate(sorted(affinity(bdf)))}
            if key == "driver" and plan["network"]["up"]:
                run("ip", "link", "set", "dev", iface, "down")
            set_value(key, target, bdf, iface)
            observed = current(key, bdf, iface)
            if observed != target:
                raise RuntimeError(f"{key}: readback mismatch")
            change["observed"] = observed
        save_history(path, [*driver_backups(records).values(), *baselines(records)])
    except Exception as e:
        raise RuntimeError(f"{e}. Rollback: {restore(path)}") from e
    return plan


def boot_state():
    return {
        v.split("=", 1)[0]: v.split("=", 1)[1]
        for v in read(Path("/proc/cmdline")).split()
        if v.startswith(("isolcpus=", "nohz_full=", "rcu_nocbs="))
    }


def grub_plan(values):
    args = {}
    for key in ("isolcpus", "nohz_full", "rcu_nocbs"):
        if key not in values:
            continue
        raw = values[key]
        flags = []
        if key == "isolcpus":
            parts = raw.split(",")
            while parts and parts[0] in {"domain", "managed_irq", "nohz"}:
                flags.append(parts.pop(0))
            raw = ",".join(parts)
        if raw:
            cpulist(raw)
            if len(expand(raw)) >= len(expand(read(CPU / "online"))):
                raise ValueError("Keep housekeeping CPUs")
        args[key] = ",".join([*flags, raw]) if raw else ""
    if not args:
        raise ValueError("Select at least one kernel setting")
    return args


def grub_text(args):
    # Drop-in is sourced after the system defaults. Only validated CPU lists are interpolated.
    patterns = "|".join(k + "=*" for k in args)
    add = " ".join(f"{k}={v}" for k, v in args.items() if v)
    lines = ["# OpenISAC Studio"]
    for name in ("GRUB_CMDLINE_LINUX", "GRUB_CMDLINE_LINUX_DEFAULT"):
        lines.extend(
            [
                '_ois=""',
                f"for _arg in ${{{name}:-}}; do",
                f'  case "$_arg" in {patterns}) ;; *) _ois="${{_ois}} ${{_arg}}" ;; esac',
                "done",
                f'{name}="${{_ois# }}"',
            ]
        )
    lines.append(f'GRUB_CMDLINE_LINUX_DEFAULT="${{GRUB_CMDLINE_LINUX_DEFAULT}} {add}"')
    lines.append("unset _ois _arg")
    return "\n".join(lines) + "\n"


def grub_action(action, values):
    backup = STATE / "grub.json"
    old = json.loads(backup.read_text()) if backup.exists() else None
    live = boot_state()
    if action == "grub-status":
        return {
            "live": live,
            "expected": old["target"] if old else None,
            "pending": bool(old and any(live.get(k, "") != v for k, v in old["target"].items())),
        }
    if action == "grub-restore":
        if not old:
            raise ValueError("No boot backup")
        if old["content"] is None:
            GRUB.unlink(missing_ok=True)
        else:
            GRUB.write_text(old["content"])
        run("update-grub")
        backup.unlink()
        return {"restored": True, "live": live}
    target = grub_plan(values)
    text = grub_text(target)
    if action == "grub-preview":
        return {"live": live, "target": target, "file": str(GRUB), "content": text}
    if old or not GRUB.parent.is_dir() or not shutil.which("update-grub"):
        raise ValueError("Restore the previous GRUB transaction first or check update-grub support")
    persist(backup, dict(content=GRUB.read_text() if GRUB.exists() else None, target=target))
    try:
        GRUB.write_text(text)
        run("update-grub")
        if GRUB.read_text() != text:
            raise RuntimeError("GRUB drop-in readback failed")
    except Exception:
        grub_action("grub-restore", {})
        raise
    return grub_action("grub-status", {})


def execute(request):
    action = request["action"]
    path = STATE / "runtime.json"
    if action == "grub-apply" and request.get("expected") != grub_action(
        "grub-preview", request.get("values", {})
    ):
        raise ValueError("Boot settings changed. Preview again.")
    if action in {"grub-preview", "grub-apply", "grub-restore", "grub-status"}:
        return grub_action(action, request.get("values", {}))
    if action in {"driver-restore-preview", "driver-restore"}:
        records = history(path)
        saved = driver_backups(records).get(request.get("bdf"))
        if not saved:
            raise ValueError("No Studio driver backup for this port")
        if driver(saved["bdf"]) != "vfio-pci":
            raise ValueError("PCI driver has changed")
        if action == "driver-restore-preview":
            return saved
        if request.get("expected") != saved:
            raise ValueError("Backup changed. Preview again.")
        index = next(i for i, record in enumerate(records) if record is saved)
        return restore(path) if index == len(records) - 1 else restore(path, index)
    if action == "restore":
        return restore_defaults(path, request)
    if action == "status":
        records = history(path)
        return {
            "defaults": baselines(records),
            "revision": revision(path),
            "drivers": driver_backups(records),
            **grub_action("grub-status", {}),
        }
    if action not in {"preview", "apply"}:
        raise ValueError("Unknown tuning action")
    plan = prepare(request)
    if action == "preview":
        return plan
    if request.get("expected") != plan:
        raise ValueError("Host settings changed. Preview again.")
    return apply(plan, path)


def attach_child(pid, parent, uid):
    """Move only a waiting child of the requesting Studio process to the application slice."""
    pid = int(pid)
    status = read(Path(f"/proc/{pid}/status"))
    ppid = int(re.search(r"^PPid:\s+(\d+)", status, re.M)[1])
    owners = set(map(int, re.search(r"^Uid:\s+(.+)$", status, re.M)[1].split()))
    if parent != ppid or owners != {uid} or uid == 0:
        raise ValueError("Expected an unprivileged child of the socket peer")
    name = f"openisac-{pid}.scope"
    run(
        "busctl",
        "call",
        "org.freedesktop.systemd1",
        "/org/freedesktop/systemd1",
        "org.freedesktop.systemd1.Manager",
        "StartTransientUnit",
        "ssa(sv)a(sa(sv))",
        name,
        "fail",
        "2",
        "Slice",
        "s",
        "rt-workload.slice",
        "PIDs",
        "au",
        "1",
        str(pid),
        "0",
    )
    for _ in range(100):
        if "/rt-workload.slice/" + name in read(Path(f"/proc/{pid}/cgroup")):
            return {"ok": True, "scope": name}
        time.sleep(0.02)
    raise RuntimeError("Could not verify application scope")


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        try:
            parent, uid, _ = struct.unpack(
                "3i", self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )
            if uid != self.server.studio_uid:
                raise PermissionError("Unexpected Studio account")
            payload = json.loads(self.rfile.readline(131072))
            if payload.get("action") == "attach":
                result = attach_child(payload["pid"], parent, uid)
            else:
                result = execute(payload)
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
        self.wfile.write(json.dumps(result).encode() + b"\n")


def call(payload, *, timeout=200):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(timeout)
        sock.connect(str(SOCKET))
        sock.sendall(json.dumps(payload).encode() + b"\n")
        return json.loads(sock.makefile("rb").readline())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uid", type=int, required=True)
    parser.add_argument("--systemd", action="store_true")
    args = parser.parse_args()
    if os.geteuid() != 0 or args.uid <= 0:
        raise SystemExit("Start as root and select the unprivileged Studio UID")
    os.umask(0o077)
    STATE.mkdir(mode=0o700, exist_ok=True)
    if args.systemd:
        if os.getenv("LISTEN_PID") != str(os.getpid()) or os.getenv("LISTEN_FDS") != "1":
            raise SystemExit("Expected a single systemd tuning socket")
        with socketserver.UnixStreamServer(str(SOCKET), Handler, bind_and_activate=False) as server:
            server.socket.close()
            server.socket = socket.socket(fileno=3)
            if server.socket.getsockname() != str(SOCKET):
                raise SystemExit("Unexpected tuning socket")
            server.studio_uid = args.uid
            server.serve_forever()
        return
    if SOCKET.exists():
        try:
            call({"action": "status"}, timeout=3)
        except ConnectionRefusedError:
            pass
        else:
            raise SystemExit("Studio tuning is already running")
    SOCKET.parent.mkdir(mode=0o755, exist_ok=True)
    SOCKET.parent.chmod(0o711)
    SOCKET.unlink(missing_ok=True)
    with socketserver.UnixStreamServer(str(SOCKET), Handler) as server:
        server.studio_uid = args.uid
        os.chown(SOCKET, args.uid, -1)
        try:
            server.serve_forever()
        finally:
            SOCKET.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
