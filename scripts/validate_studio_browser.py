"""Check Studio's shipped JS with temporary YAML and a simulated NIC.

Install Playwright and run `playwright install chromium` or pass --chromium.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from unittest.mock import patch

from playwright.sync_api import sync_playwright, expect
import uvicorn
import yaml

from config_web_editor import ConfigEditorApp
from openisac_studio import executor, web

ROOT = Path(__file__).resolve().parents[1]


def exercise(page, directory):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    tools = page.locator(".st-tools")
    expect(tools).to_have_attribute("data-plan-backend", "cpu")
    expect(page.locator(".hero, .tabbar, #themeToggle, #hardwareOpen, #configSearch")).to_have_count(0)
    theme = page.locator("html").get_attribute("data-theme")
    toggle = page.get_by_role("button", name="主题")
    toggle.click()
    expect(page.locator("html")).not_to_have_attribute("data-theme", theme)
    toggle.click()
    page.get_by_role("button", name="硬件资源").click()
    expect(page.locator("#hardware")).to_be_visible()
    page.locator("#hwClose").click()
    search = tools.get_by_role("searchbox")
    search.fill("fft_size")
    expect(page.locator('.kv-row[data-field="fft_size"]')).to_be_visible()
    search.fill("missing_field_12345")
    expect(page.locator(".kv-row:visible")).to_have_count(0)
    search.fill("")
    side = "bs"

    def module(name):
        page.locator(f'nav button[data-module="{name}"]').click()
        return set(
            page.locator(".section-card:visible .kv > .kv-row:visible").evaluate_all(
                "rows => rows.map(row => row.dataset.field)"
            )
        )

    def node(name, enabled):
        expect(page.locator(f'.st-node[data-module="{name}"]')).to_have_attribute(
            "data-enabled", str(enabled).lower()
        )

    def field(key):
        return page.locator(f'.kv-row[data-field="{key}"]:visible').locator("input,select").first

    def load(name):
        with page.expect_response(
            lambda r: r.url.endswith("/api/cpu-plan") and r.request.post_data_json.get("template") == name
        ) as response:
            page.select_option('[aria-label="Template"]', name)
        assert response.value.ok and response.value.json()["threads"]

    def save():
        with page.expect_response("**/api/config/save") as response:
            page.click("#saveBtn")
        assert response.value.ok, response.value.text()
        expect(page.locator("#saveBtn")).to_be_enabled()
        return yaml.safe_load((directory / (side.upper() + ".yaml")).read_text())

    for side in ("bs", "ue"):
        page.get_by_role("button", name=side.upper(), exact=True).click()
        load(side.upper() + "_X310_Duplex.yaml")
        module("frame")
        for key, text in [("fft_size", "4096"), ("num_symbols", "128"), ("sync_pos", "12")]:
            control = field(key)
            original = control.input_value()
            control.focus()
            control.press("Control+a")
            page.keyboard.type(text, delay=40)
            expect(control).to_have_value(text)
            if key == "fft_size":
                expect(page.locator(".planner-axis").first).to_contain_text("4095")
                page.keyboard.press("ArrowLeft")
                page.keyboard.press("Backspace")
                page.keyboard.type("9")
                expect(control).to_have_value("4096")
                assert control.evaluate("el=>el.selectionStart") == 3
            expect(control).to_be_focused()
            control.fill(original)
            control.press("Tab")
            expect(control).not_to_be_focused()
        # The union of all module views must cover the entire active form.
        page.select_option('[aria-label="Backend"]', "cuda")
        expect(tools).to_have_attribute("data-plan-backend", "cuda")
        ids = page.locator("nav button[data-module]").evaluate_all(
            "buttons=>buttons.map(b=>b.dataset.module)"
        )
        fields = {key: module(key) for key in ids}
        page.locator("nav button").first.click()
        all_keys = set(
            page.locator(".section-card:visible .kv > .kv-row:visible").evaluate_all(
                "rows=>rows.map(row=>row.dataset.field)"
            )
        )
        raw = {"logging.modules", "uplink_cpu_cores", "downlink_cpu_cores", "sensing_cpu_cores"}
        assignments = {
            "device_args",
            "clock_source",
            "time_source",
            "tx_device_args",
            "tx_clock_source",
            "tx_time_source",
            "tx_channel",
            "wire_format_tx",
            "rx_channel",
            "downlink.rx_antenna",
            "downlink.rx_wire_format",
            "uplink.rx_device_args",
            "uplink.rx_channel",
            "uplink.rx_antenna",
            "uplink.rx_clock_source",
            "uplink.rx_time_source",
            "uplink.rx_wire_format",
            "sensing.rx_device_args",
            "sensing.rx_channel_count",
            "sensing.rx_channels",
            "sensing.rx_clock_source",
            "sensing.rx_time_source",
            "sensing.rx_wire_format",
        }
        raw.update(assignments)
        assert all_keys - set.union(*fields.values()) == all_keys & raw, all_keys - set.union(
            *fields.values()
        )
        assert fields["udp_input"] == {"udp_input_ip", "udp_input_port"}
        assert "udp_output_port" in fields["udp_output"]
        assert all(
            k.startswith(("udp_output_", "udp_egress_")) or k == "default_out_ip"
            for k in fields["udp_output"]
        )
        assert "control_port" in fields["zmq"] and not any(k.startswith("udp_") for k in fields["zmq"])
        assert (
            "decoder_iterations" not in fields["ldpc_encode"]
            and "decoder_iterations" in fields["ldpc_decode"]
        )
        assert "uplink.enabled" in fields["uplink"] and "uplink.ertm_to_enable" in fields["ertm"]
        assert "tx_gain" in fields["radio_tx"] and "rx_gain" in fields["radio_rx"]
        assert not fields["radio_tx"] & fields["radio_rx"]
        assert not any(k.startswith("uplink.") for k in fields["radio_tx"])
        assert not fields["arq"] & fields["uplink"]
        print(side, len(ids), "modules", len(all_keys), "active fields", flush=True)
        module("uplink")
        field("duplex_mode").select_option("fdd")
        assert "uplink.center_freq" in module("uplink")
        assert "uplink.center_freq" not in module("radio_tx")
        if side == "bs":
            page.get_by_role("button", name="系统设置").click()
            page.locator(".system").get_by_role("button", name="网卡数据路径").click()
            nic = page.locator(".nic")
            nic.locator("select[aria-label='UHD device']").select_option("uplink.rx_device_args")
            nic.get_by_text("UHD DPDK", exact=True).click()
            with page.expect_request("**/api/cpu-plan") as plan:
                nic.get_by_text("写入 YAML 草稿").click()
            draft = plan.value.post_data_json
            assert "use_dpdk=1" in draft["scalars"].pop("uplink.rx_device_args")
            assert "use_dpdk" not in str(draft)
            expect(page.locator(".system aside").get_by_text("DPDK", exact=True)).to_be_visible()
            with page.expect_request("**/api/cpu-plan") as plan:
                nic.get_by_text("恢复继承参数").click()
            expect(page.locator(".system aside").get_by_text("DPDK", exact=True)).to_have_count(0)
            assert "use_dpdk" not in str(plan.value.post_data_json)
            page.locator(".system").get_by_role("button", name="内核网卡").click()
            system = page.locator(".system")
            port = system.locator("select").filter(has_text="data0")
            port.select_option("0000:03:00.0")
            cpu = system.get_by_label("CPU 4", exact=True)
            expect(cpu).to_contain_text("●")
            expect(system.get_by_label("CPU 3", exact=True)).not_to_contain_text("●")
            cpu.click()
            expect(cpu).to_have_attribute("aria-pressed", "true")
            port.select_option("")
            port.select_option("0000:03:00.0")
            expect(cpu).to_have_attribute("aria-pressed", "false")
            page.keyboard.press("Escape")
        else:
            module("sync")
            field("hardware_sync").check()
            expect(page.locator('[data-edge="ertm-sync"]')).to_be_visible()
        page.select_option('[aria-label="Backend"]', "cpu")
        load(side.upper() + "_Sim_eRTM.yaml")
        node("ertm", True)
        if side == "bs":
            for name in ("sensing_rx", "sensing", "rd", "recording"):
                node(name, False)
            module("sensing_rx")
            channels = field("sensing.rx_channel_count")
            channels.fill("1")
            expect(channels).to_be_focused()
            node("sensing", True)
            module("measurement")
            field("measurement_enable").check()
            node("udp_input", False)
            node("ertm", False)
            field("measurement_enable").uncheck()
            node("ertm", True)
            expect(page.locator('[data-edge="ertm-ldpc_encode"]')).to_be_visible()
        else:
            module("ertm")
            page.get_by_role("button", name="绑核与日志").click()
            page.locator('[aria-label="log ertm"]').select_option("debug")
            page.locator('.module-binding select[aria-label="ue.process_proc"]').select_option("7")
            saved = save()
            assert saved["logging"]["modules"]["ertm"] == "debug"
            assert saved["cpu_cores"]["downlink_cpu_cores"][1] == 7
            page.locator(".st-properties").get_by_text("启动默认值", exact=True).click()
            page.get_by_role("button", name="系统设置").click()
            system = page.locator(".system")
            expect(system.get_by_text("网卡数据路径")).to_have_count(0)
            expect(system.locator(".permission")).to_contain_text("仅预览")
            expect(system.locator(".live-value")).to_have_text(
                ["当前 · performance", "当前 · -1", "当前 · 100"]
            )
            expect(system.locator("[aria-label=governor] option")).to_have_count(3)
            system.locator("[aria-label=sched_rr]").fill("10")
            system.get_by_text("刷新当前值").click()
            expect(system.locator("[aria-label=sched_rr]")).to_have_value("10")
            system.get_by_label("GRUB 启动隔离").check()
            expect(system.locator(".sets button").first).to_contain_text("1-2")
            expect(system.locator('.physical [data-kind="performance"]')).to_have_count(2)
            expect(system.locator('.physical [data-kind="compact"]').first).to_contain_text("小核")
            expect(system.get_by_text("预览", exact=True)).to_be_disabled()
            expect(system.locator(".demand")).to_contain_text("ue.process_proc")
            reference = system.locator(".demand").text_content()
            system.get_by_text("全部采用参考").click()
            system.get_by_label("CPU 7", exact=True).click()
            system.get_by_text("预览", exact=True).click()
            expect(system.locator("table tbody tr")).to_have_count(3)
            expect(system.get_by_text("应用", exact=True)).to_be_disabled()
            expect(system.get_by_label("systemd 核集合")).to_be_checked()
            system.get_by_role("button", name="systemd", exact=True).click()
            expect(system.locator(".sets button")).to_have_count(4)
            expect(system.locator(".demand")).to_have_text(reference)
            expect(system.get_by_text("预览", exact=True)).to_be_disabled()
            system.get_by_label("CPU 2", exact=True).click()
            expect(system.get_by_text("预览", exact=True)).to_be_enabled()
            page.keyboard.press("Escape")
            module("sensing")
            field("sensing.bi_enabled").uncheck()
            for backend in ("cpu", "cuda"):
                page.select_option('[aria-label="Backend"]', backend)
                expect(tools).to_have_attribute("data-plan-backend", backend)
                node("ertm", True)
                for name in ("sensing", "reference", "rd"):
                    node(name, False)
                expect(page.locator('[data-edge="ertm-sensing"]')).to_contain_class("unavailable")
            saved = save()
            assert not saved["sensing"]["bi_enabled"] and saved["uplink"]["ertm_to_enable"]
            for name in ("ofdm_demod", "ldpc_decode", "radio_tx"):
                expect(page.locator(f'[data-edge="{name}-ertm"]')).to_be_visible()
        module("uplink")
        field("uplink.enabled").uncheck()
        node("ertm", False)
        node("radio_rx", side == "ue")
        node("radio_tx", side == "bs")
        assert not errors, errors

    def probe(route):
        request = route.request.post_data_json
        if request["backend"] == "uhd":
            d = dict(model="X310", serial="1234", id="192.168.30.2", addr="192.168.30.2")
            if request.get("device"):
                d.update(rx=[["TX/RX", "RX2"]] * 2, tx=[["TX/RX"]] * 2)
        else:
            d = dict(model="OmniCore SDR", id="OC123", serial="OC123", rx=[["RX"]] * 2, tx=[[], []])
        route.fulfill(json={"devices": [d]})

    devices = page.locator(".devices")

    def open_devices(node_id):
        module(node_id)
        page.locator("#radioEntry").get_by_role("button", name="设备与通道", exact=True).click()
        expect(devices).to_be_visible()

    def offline(route):
        if route.request.post_data_json["backend"] == "uhd":
            route.fulfill(status=400, json={"error": "Probe timed out"})
        else:
            route.fulfill(json={"devices": []})

    page.route("**/api/radios", offline)
    load("UE_X310_Duplex.yaml")
    open_devices("radio_rx")
    expect(devices.get_by_text("离线配置", exact=True)).to_be_visible()
    expect(devices.locator("[role=alert]")).to_have_count(0)
    expect(devices.locator(".role[aria-pressed=true]")).to_contain_text("下行接收")
    devices.get_by_label("Clock source").select_option("internal")
    devices.get_by_label("Time source").select_option("external")
    devices.get_by_label("addr", exact=True).fill("192.168.80.2")
    devices.get_by_label("rx count").select_option("4")
    devices.locator(".role").last.click()
    devices.locator(".ports button").last.click()
    devices.get_by_label("Wire format").select_option("sc8")
    devices.get_by_text("写入 YAML 草稿").click()
    saved = save()
    assert saved["downlink"]["rx_channel"] == 3 and saved["downlink"]["rx_wire_format"] == "sc8"
    assert saved["radio_device"]["clock_source"] == "internal"
    assert saved["radio_device"]["time_source"] == "external"
    assert "addr=192.168.80.2" in saved["radio_device"]["device_args"]
    load("UE_OmniSDR.yaml")
    open_devices("radio_rx")
    expect(devices.get_by_text("离线配置", exact=True)).to_be_visible()
    devices.get_by_label("Serial").fill("OFF123")
    devices.locator(".ports button").last.click()
    devices.get_by_text("写入 YAML 草稿").click()
    saved = save()
    assert saved["radio_device"]["device_args"] == "serial=OFF123,rx_mask=2,tx_mask=1"
    side = "bs"
    page.get_by_role("button", name="BS", exact=True).click()
    load("BS_X310_Duplex.yaml")
    open_devices("radio_rx")
    expect(devices.locator(".role[aria-pressed=true]")).to_contain_text("上行接收")
    devices.get_by_text("添加设备", exact=False).click()
    second = devices.locator("article").nth(1)
    second.get_by_label("addr", exact=True).fill("192.168.90.2")
    second.get_by_label("Clock source").select_option("internal")
    second.get_by_label("Time source").select_option("external")
    second.locator(".ports button").nth(2).click()
    antenna = devices.get_by_label("RX antenna", exact=True)
    expect(antenna).to_have_value("")
    antenna.select_option("TX/RX")
    devices.get_by_text("写入 YAML 草稿").click()
    open_devices("sensing_rx")
    expect(devices.locator(".role[aria-pressed=true]")).to_have_count(0)
    devices.get_by_role("button", name="＋ 感知接收").click()
    expect(second.get_by_label("Clock source")).to_have_value("internal")
    expect(second.get_by_label("Time source")).to_have_value("external")
    second.locator(".ports button").last.click()
    devices.get_by_text("写入 YAML 草稿").click()
    saved = save()
    assert (
        saved["clock_time"]["clock_source"] == "external" and saved["clock_time"]["time_source"] == "internal"
    )
    assert (
        saved["uplink"]["rx_clock_source"] == "internal" and saved["uplink"]["rx_time_source"] == "external"
    )
    assert saved["uplink"]["rx_antenna"] == "TX/RX"
    open_devices("radio_rx")
    expect(antenna).to_have_value("TX/RX")
    antenna.select_option("")
    devices.get_by_text("写入 YAML 草稿").click()
    assert not save()["uplink"].get("rx_antenna")
    channel = saved["sensing"]["rx_channels"][0]
    assert channel["clock_source"] == "internal" and channel["time_source"] == "external"
    assert channel["device_args"] == saved["uplink"]["rx_device_args"] == "addr=192.168.90.2"
    side = "ue"
    page.get_by_role("button", name="UE", exact=True).click()
    page.unroute("**/api/radios", offline)
    page.route("**/api/radios", probe)
    module("radio")
    field("radio_backend").select_option("uhd")
    expect(page.locator("#radioEntry button")).to_have_count(0)
    expect(devices).to_have_count(0)
    open_devices("radio_rx")
    expect(devices.get_by_text("读取通道", exact=True)).to_be_visible()
    page.keyboard.press("Escape")
    side = "bs"
    page.get_by_role("button", name="BS", exact=True).click()
    load("BS_X310_Duplex.yaml")
    open_devices("radio_rx")
    devices.get_by_text("读取通道", exact=True).click()
    devices.locator(".ports button").last.click()
    expect(antenna.locator("option")).to_have_text(["设备默认", "TX/RX", "RX2"])
    antenna.select_option("RX2")
    devices.locator(".role").first.click()
    devices.locator(".ports button").first.click()
    devices.get_by_text("写入 YAML 草稿").click()
    saved = save()
    assert saved["uplink"]["rx_channel"] == 1 and saved["uplink"]["rx_antenna"] == "RX2"
    load("BS_OmniSDR_1T2R.yaml")
    open_devices("sensing_rx")
    expect(devices.locator(".role[aria-pressed=true]")).to_contain_text("感知 0")
    devices.get_by_label("RX gain").fill("37")
    devices.get_by_label("Alignment").fill("45")
    for i, port in enumerate([0, 2, 2]):
        devices.locator(".role").nth(i).click()
        devices.locator(".ports button").nth(port).click()
    expect(devices.get_by_text("写入 YAML 草稿")).to_be_disabled()
    devices.locator(".ports button").nth(3).click()
    devices.get_by_text("写入 YAML 草稿").click()
    saved = save()
    assert saved["radio_device"]["device_args"] == "serial=OC123,rx_mask=3,tx_mask=1"
    assert saved["sensing"]["rx_channels"][0]["rx_gain"] == 37
    assert saved["sensing"]["rx_channels"][0]["alignment"] == 45
    assert [c["usrp_channel"] for c in saved["sensing"]["rx_channels"]] == [0, 1]
    side = "ue"
    page.get_by_role("button", name="UE", exact=True).click()
    load("UE_X310_Duplex.yaml")
    open_devices("radio_tx")
    expect(devices.locator(".role[aria-pressed=true]")).to_contain_text("上行发射")
    expect(devices.get_by_text("写入 YAML 草稿")).to_be_enabled()
    devices.get_by_text("读取通道", exact=True).click()
    devices.locator(".role").last.click()
    devices.locator(".ports button").last.click()
    devices.get_by_text("写入 YAML 草稿").click()
    saved = save()
    assert saved["downlink"]["rx_channel"] == 1
    assert "addr=192.168.30.2" in saved["radio_device"]["device_args"]
    load("UE_X310_Duplex.yaml")
    expect(page.get_by_role("button", name="核心隔离", exact=True)).to_have_count(0)
    page.get_by_role("button", name="系统设置", exact=True).click()
    page.locator(".system").get_by_role("button", name="systemd", exact=True).click()
    page.locator(".system").get_by_text("按已生效的核心调优 →").click()
    expect(page.locator(".allocation tbody tr").first).to_be_visible()
    expect(page.locator(".allocation [aria-label='ue NUMA']")).to_be_visible()
    expect(page.locator(".allocation [aria-label='bs NUMA']")).to_have_count(0)
    allocation = page.locator(".allocation")
    scope = allocation.locator(".scope input")
    expect(scope).to_be_checked()
    expect(allocation.locator(".core-grid .checks").first).to_contain_text("SMT")
    expect(allocation.locator(".irq-state").first).to_contain_text("IRQ")
    expect(allocation.locator("thead")).to_contain_text("运行策略")
    expect(allocation.locator("tbody tr").first.locator("select").first.locator("option")).to_have_text(
        ["辅助核", "普通核", "隔离核", "深度隔离核"]
    )
    for scoped in (False, True):
        with page.expect_response("**/api/allocate") as response:
            scope.set_checked(scoped)
        assert response.value.request.post_data_json["scope"] is scoped
        expect(scope).to_be_enabled()
    allocation.locator("summary").filter(has_text="IRQ").click()
    core = allocation.locator(".physical button").first
    core.click()
    expect(core).to_have_attribute("aria-pressed", "true")
    allocation.get_by_text("取消预留").click()
    expect(core).to_have_attribute("aria-pressed", "false")
    allocation.get_by_role("button", name="网卡数据路径").click()
    nic = page.locator(".nic")
    expect(nic.locator("select[aria-label=NIC]")).to_have_value("0000:03:00.0@data0")
    nic.get_by_text("UHD DPDK", exact=True).click()
    expect(nic.get_by_text("预览驱动变更")).to_have_count(0)
    assert nic.locator("select[aria-label=NIC]").bounding_box()["width"] > 300
    assert nic.locator("input[aria-label=mac]").bounding_box()["width"] > 150
    for key, val in [("main", "0"), ("worker", "1")]:
        nic.locator(f'input[aria-label="{key}"]').fill(val)
    nic.get_by_text("预览 UHD").click()
    expect(nic.locator("pre")).to_contain_text("dpdk_num_desc=1024")
    nic.get_by_text("保存 UHD").click()
    expect(nic.locator("[role=status]")).to_contain_text("studio-uhd.conf")
    before = (directory / "UE.yaml").read_bytes()
    nic.get_by_text("写入 YAML 草稿").click()
    assert (directory / "UE.yaml").read_bytes() == before
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")
    saved = save()
    assert saved["radio_device"]["device_args"].endswith("use_dpdk=1")
    page.get_by_role("button", name="系统设置").click()
    page.locator(".system").get_by_role("button", name="网卡数据路径").click()
    expect(nic.locator("select[aria-label=NIC]")).to_be_enabled()
    nic.get_by_text("Linux 内核协议栈", exact=True).click()
    nic.get_by_text("写入 YAML 草稿").click()
    page.keyboard.press("Escape")
    assert save() == yaml.safe_load((ROOT / "config/UE_X310_Duplex.yaml").read_text())
    assert not errors, errors


def check_runtime(page, work):
    program = work / "UE"
    program.write_text(
        "#!"
        + sys.executable
        + """
import json, os, signal, time, zmq
signal.signal(signal.SIGINT, lambda *_:exit(0))
sock = zmq.Context.instance().socket(zmq.XPUB)
sock.bind(f"ipc://@openisac.studio.v1.{os.geteuid()}.{os.getpid()}")
metrics = {}
sensing = dict(channels=1, iq=[], rd=dict(backend=True, mti=False, cfar=True, stride=20, decimation=1))
for _ in range(300):
    while sock.poll(0):
        msg = sock.recv()
        if msg[1:] == b"profile/radio_rx":
            metrics = {"radio_rx":dict(calls=1,samples=1,rate=10,mean_us=125)} if msg[0] else {}
    sock.send_string("status " + json.dumps(dict(version=1,pid=os.getpid(),side="ue",
                                                  metrics=metrics,sensing=sensing)))
    time.sleep(.1)
"""
    )
    program.chmod(0o700)
    page.select_option('[aria-label="Backend"]', "cpu")
    page.get_by_role("button", name="运行监控").click()
    dialog = page.locator(".monitor")
    expect(dialog.get_by_label("Studio 网卡配置")).to_be_checked()
    expect(dialog.get_by_label("systemd 核集合")).to_be_checked()
    page.keyboard.press("Escape")
    bar = page.locator("#st-run")
    start = bar.get_by_text("启动", exact=True)
    stop = bar.get_by_text("停止", exact=True)
    expect(stop).to_be_disabled()
    rx = page.locator('.st-node[data-module="radio_rx"]')
    rx.click()
    profile = page.get_by_label("性能分析", exact=True)
    expect(profile).not_to_be_checked()
    profile.check()
    expect(rx.locator("circle")).to_have_count(1)
    with patch.object(executor, "call", return_value={"ok": True}) as attach:
        page.once("dialog", lambda d: d.accept())
        start.click()
        expect(bar.get_by_role("status")).to_contain_text("PID")
        pid = page.request.get(page.url.rstrip("/") + "/api/runtime?brief=1").json()["programs"]["ue"]
        assert pid["uhd"] and pid["scope"] and pid["backend"] == "cpu"
        attach.assert_any_call({"action": "attach", "pid": pid["pid"]})
        expect(rx.locator("text.profiling")).to_contain_text("125.0 µs")
        profile.uncheck()
        expect(rx.locator("text.profiling")).to_have_count(0)
        profile.check()
        expect(rx.locator("text.profiling")).to_contain_text("125.0 µs")
        page.locator('.st-node[data-module="rd"]').click()
        expect(page.locator(".st-live")).to_contain_text("MTI 关闭 · CFAR 开启")
        expect(page.locator('.st-node[data-module="rd"] rect')).to_have_css("stroke-dasharray", "none")
        expect(page.locator('[data-field="sensing.enable_mti"] input:visible')).to_be_checked()
        expect(
            page.locator('[data-field="sensing.backend_processing_enabled"] input:visible')
        ).not_to_be_checked()
        expect(page.locator(".st-properties")).to_contain_text("启动默认值")
        page.get_by_role("button", name="BS", exact=True).click()
        expect(page.locator(".st-live")).to_have_count(0)
        expect(stop).to_be_disabled()
        page.get_by_role("button", name="UE", exact=True).click()
        stop.click()
        expect(start).to_be_enabled()
        expect(rx.locator("text.profiling")).to_have_count(0)
        assert (
            page.request.get(page.url.rstrip("/") + "/api/runtime?brief=1").json()["programs"]["ue"]["code"]
            is not None
        )


def check_defaults(page, work):
    state = {"sched_rr": 100, "rt_runtime": 950000}
    with (
        patch.object(executor, "STATE", work),
        patch.object(executor, "current", side_effect=lambda key, *_: state[key]),
        patch.object(executor, "set_value", side_effect=lambda key, value, *_: state.update({key: value})),
    ):
        page.route("**/api/hardware", lambda route: route.fulfill(json=dict(scheduling=state)))
        page.route(
            "**/api/tuning", lambda route: route.fulfill(json=executor.execute(route.request.post_data_json))
        )
        page.get_by_role("button", name="系统设置").click()
        system = page.locator(".system")
        reset = system.get_by_text("恢复系统默认", exact=True)
        expect(reset).to_be_disabled()
        for key, value in [("sched_rr", "10"), ("rt_runtime", "900000"), ("sched_rr", "20")]:
            system.locator(f"[aria-label={key}]").fill(value)
            system.get_by_text("预览", exact=True).click()
            system.get_by_text("应用", exact=True).click()
            expect(system.get_by_text("当前 · " + value, exact=True)).to_be_visible()
        dialogs = []
        page.once("dialog", lambda d: (dialogs.append(d.message), d.accept()))
        reset.click()
        expect(reset).to_be_disabled()
        expect(system.get_by_text("当前 · 100", exact=True)).to_be_visible()
        assert "950000" in dialogs[0] and "→ 100" in dialogs[0]
        assert state == {"sched_rr": 100, "rt_runtime": 950000}
        page.keyboard.press("Escape")
        page.unroute("**/api/tuning")
        page.unroute("**/api/hardware")


def check_vfio(page, port):
    """A bound VFIO port disappears from Linux's network interface list."""
    bound = False
    snapshot = dict(
        bdf=port["bdf"],
        iface=port["name"],
        changes=[dict(key="driver", before=port["driver"], target="vfio-pci")],
        network=dict(mac=port["mac"], mtu=1500),
    )

    def hardware(route):
        device = dict(bdf=port["bdf"], driver="vfio-pci", kind="NIC")
        route.fulfill(
            json=dict(ports=[] if bound else [port], pci=[device] if bound else [], network={"uhd": {}})
        )

    def tune(route):
        nonlocal bound
        payload = route.request.post_data_json
        action = payload["action"]
        if action == "status":
            return route.fulfill(json=dict(transaction=snapshot if bound else None))
        assert payload["bdf"] == port["bdf"]
        if action in ("preview", "driver-restore-preview"):
            assert bound == (action == "driver-restore-preview")
            return route.fulfill(json=snapshot)
        assert action == ("driver-restore" if bound else "apply")
        assert payload["expected"] == snapshot
        bound = not bound
        route.fulfill(json={"ok": True})

    page.route("**/api/hardware", hardware)
    page.route("**/api/tuning", tune)
    page.get_by_role("button", name="系统设置").click()
    page.locator(".system").get_by_role("button", name="网卡数据路径").click()
    nic = page.locator(".nic")
    expect(page.locator(".system .permission")).to_contain_text("系统调优权限已就绪")
    for mode, action, driver in [
        ("UHD DPDK", "绑定 VFIO", "vfio-pci"),
        ("Linux 内核协议栈", "恢复内核驱动", "igc"),
    ]:
        nic.get_by_text(mode, exact=True).click()
        button = nic.get_by_role("button", name=action)
        expect(button).to_be_disabled()
        nic.get_by_text("预览驱动变更").click()
        button.click()
        expect(nic.locator("[role=status]")).to_contain_text(driver)
        expect(nic.locator("select[aria-label=NIC]")).to_have_value(port["bdf"] + "@" + port["name"])
    assert not bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", help="Use a local Chromium executable instead of Playwright's default")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory, socket.socket() as sock:
        work = Path(directory)
        server = uvicorn.Server(
            uvicorn.Config(web.create_app(ConfigEditorApp(ROOT, work)), log_level="warning")
        )
        sock.bind(("127.0.0.1", 0))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=args.chromium)
                page = browser.new_page(viewport={"width": 1600, "height": 900}, locale="zh-CN")
                page.set_default_timeout(7000)
                port = dict(
                    bdf="0000:03:00.0",
                    driver="mlx5_core",
                    name="data0",
                    mac="00:01:02:03:04:05",
                    ipv4_cidrs=["192.168.30.1/24"],
                    state="up",
                )
                page.route(
                    "**/api/hardware",
                    lambda route: route.fulfill(
                        json={
                            "cpus": [
                                dict(
                                    id=i,
                                    allowed=True,
                                    online=True,
                                    socket=0,
                                    numa=0,
                                    core=i % 4,
                                    core_class="performance" if i % 4 < 2 else "compact",
                                    siblings=[i % 4, i % 4 + 4],
                                )
                                for i in range(8)
                            ],
                            "scheduling": dict(
                                governor=["performance"],
                                available=["performance", "powersave"],
                                rt_runtime="-1",
                                sched_rr="100",
                            ),
                            "boot": ["isolcpus=1-2"],
                            "ports": [port],
                            "irqs": [
                                dict(irq=78, name="PCI data0-TxRx-0", effective=[4]),
                                dict(irq=79, name="async", effective=[3]),
                            ],
                            "pci": [dict(bdf=port["bdf"], kind="NIC", irqs=[78, 79])],
                            "network": {"uhd": {}},
                        }
                    ),
                )
                page.route("**/api/radio-route?*", lambda route: route.fulfill(json={"interface": "data0"}))
                page.goto("http://127.0.0.1:" + str(sock.getsockname()[1]))
                exercise(page, work)
                check_runtime(page, work)
                check_defaults(page, work)
                check_vfio(page, dict(port, driver="igc", ipv4_cidrs=[], state="down"))
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=5)
    print("Studio browser checks passed")


if __name__ == "__main__":
    with (
        patch.object(web.executor, "call", side_effect=FileNotFoundError),
        patch.object(web.uhd, "all_cpu_ids", return_value=list(range(256))),
    ):
        main()
