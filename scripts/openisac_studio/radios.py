"""Discover local SDRs. Open a UHD radio for channel inspection only on request."""

from __future__ import annotations

import ipaddress
import json
import re
import subprocess


def _run(*argv):
    try:
        result = subprocess.run(argv, text=True, errors="replace", capture_output=True, timeout=18)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{argv[0]} timed out") from exc
    if result.returncode and "No UHD Devices Found" not in result.stderr + result.stdout:
        raise ValueError((result.stderr or result.stdout or argv[0])[-500:])
    return result.stdout


def _uhd():
    devices = []
    for block in _run("uhd_find_devices").split("Device Address:")[1:]:
        fields = dict(re.findall(r"^\s*(\w+):[ \t]*([^\n]*)", block, re.M))
        serial = fields.get("serial", "").strip()
        addr = fields.get("addr", "").strip()
        if addr:
            addr = str(ipaddress.IPv4Address(addr))
        if not re.fullmatch(r"[\w.-]+", serial):
            serial = ""
        if not (serial or addr):
            continue
        mgmt = fields.get("mgmt_addr", "").strip()
        if mgmt:
            mgmt = str(ipaddress.IPv4Address(mgmt))
        devices.append(
            dict(
                id=addr or serial,
                serial=serial,
                addr=addr,
                mgmt=mgmt,
                model=fields.get("product") or fields.get("type") or "USRP",
            )
        )
    return devices


def _ports(output):
    ports = {"rx": [], "tx": []}
    current = None
    for line in output.splitlines():
        match = re.search(r"\b(RX|TX) Frontend:\s*(.+)", line)
        if match:
            current = []
            ports[match[1].lower()].append(current)
        elif current is not None and "Antennas:" in line:
            current.extend(
                x.strip()
                for x in line.split("Antennas:", 1)[1].split(",")
                if x.strip() and x.strip() != "CAL"
            )
            current = None
    if not any(ports.values()):
        raise ValueError("No UHD radio frontends detected")
    return ports


def discover(backend, device=None):
    """Resolve the selection against fresh discovery, never accept raw probe arguments."""
    if backend == "omnisdr":
        devices = []
        for item in json.loads(_run("och", "find", "--json")):
            serial = str(item.get("serial") or "")
            if not re.fullmatch(r"[\w.-]+", serial):
                continue
            ports = {
                d: [["RX"] if d == "rx" else [] for _ in range(min(2, int(item[d + "_channels"])))]
                for d in ("rx", "tx")
            }
            devices.append(dict(id=serial, serial=serial, model="OmniCore SDR", **ports))
        return devices
    if backend != "uhd":
        raise ValueError("Select UHD or OmniCore SDR")
    devices = _uhd()
    if device is None:
        return devices
    for entry in devices:
        if entry["id"] == device:
            args = "addr=" + entry["addr"] if entry["addr"] else "serial=" + entry["serial"]
            if entry["mgmt"]:
                args += ",mgmt_addr=" + entry["mgmt"]
            return [{**entry, **_ports(_run("uhd_usrp_probe", "--args", args))}]
    raise ValueError("Device unavailable. Refresh the device list.")
