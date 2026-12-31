<script setup lang="ts">
import { editor } from "./editor.js";
import { computed, ref } from "vue";
const props = defineProps<{
  bs: boolean;
  backend: string;
  zh: boolean;
  path: string;
  summary: string;
  inactive: boolean;
}>();

const t = (en: string, cn: string) => (props.zh ? cn : en);
const omni = props.backend === "omnisdr";
type Device = {
  id: string;
  model: string;
  serial: string;
  addr?: string;
  mgmt?: string;
  extras?: string;
  clock: string;
  time: string;
  rx?: string[][];
  tx?: string[][];
};
type Role = {
  name: string;
  direction: "rx" | "tx";
  key: string;
  device: string;
  channel: number;
  antenna: string;
  args: string;
  format: string;
  changedFormat?: boolean;
  added?: boolean;
  sensing?: {
    rx_gain: number;
    alignment: number;
    enable_system_delay_estimation: boolean;
    clock_source: string;
    time_source: string;
  };
};
const offline = ref(false);
const sync = ref(""),
  mcs = ref(true);
const dialog = ref<HTMLDialogElement>();
const devices = ref<Device[]>([]),
  roles = ref<Role[]>([]),
  active = ref(0),
  busy = ref(false),
  error = ref("");
const current = computed(() => roles.value[active.value]);
const board = (role: Role) => devices.value.find((d) => d.id === role.device);
const ports = (role: Role) => board(role)?.[role.direction];
const antennas = (role: Role) => ports(role)?.[role.channel] || [];
const argsOf = (args: string) =>
  Object.fromEntries(
    args
      .split(",")
      .filter((x) => x.includes("="))
      .map((x) => [x.split("=")[0].trim(), x.slice(x.indexOf("=") + 1).trim()]),
  );
function match(args: string) {
  const v = argsOf(args);
  return devices.value.find((d) => (v.addr ? d.addr === v.addr : v.serial && v.serial === d.serial));
}
function add(
  name: string,
  direction: Role["direction"],
  key: string,
  args: string,
  channel: number,
  antenna: string,
  format: string,
) {
  roles.value.push({
    name,
    direction,
    key,
    args,
    device: match(args)?.id || (offline.value && devices.value.length === 1 ? devices.value[0].id : ""),
    channel,
    antenna: omni && direction === "rx" ? "RX" : antenna,
    format: format || "sc16",
  });
}
function sense() {
  const n = roles.value.filter((r) => r.key === "sense").length;
  const ch = editor.channels()[n];
  add(
    t("Sensing ", "感知 ") + n,
    "rx",
    "sense",
    ch?.device_args || editor.value("sensing.rx_device_args") || editor.radioSource("device_args"),
    Number(ch?.usrp_channel ?? n),
    ch?.rx_antenna || "",
    ch?.wire_format || editor.value("sensing.rx_wire_format"),
  );
  active.value = roles.value.length - 1;
  if (!ch) {
    current.value.changedFormat = true;
    current.value.added = true;
  }
  current.value.sensing = {
    rx_gain: ch?.rx_gain ?? 30,
    alignment: ch?.alignment ?? 63,
    enable_system_delay_estimation: ch?.enable_system_delay_estimation ?? false,
    clock_source: ch?.clock_source || "",
    time_source: ch?.time_source || "",
  };
}
function reset() {
  const base = editor.radioSource("device_args");
  const tx = (props.bs && editor.value("tx_device_args")) || base;
  const ul = editor.value("uplink.enabled") || props.inactive;
  sync.value = argsOf(tx).sync_mode || "";
  mcs.value = argsOf(tx).mcs !== "0";
  roles.value = [];
  if (props.bs || ul)
    add(
      props.bs ? t("Downlink TX", "下行发射") : t("Uplink TX", "上行发射"),
      "tx",
      "tx_channel",
      tx,
      Number(editor.radioSource("tx_channel", "0")),
      "",
      editor.value("wire_format_tx"),
    );
  if (!props.bs || ul) {
    const key = props.bs ? "uplink.rx_channel" : "rx_channel";
    add(
      props.bs ? t("Uplink RX", "上行接收") : t("Downlink RX", "下行接收"),
      "rx",
      key,
      props.bs ? editor.value("uplink.rx_device_args") || tx : base,
      Number(editor.radioSource(key, "0")),
      editor.value(props.bs ? "uplink.rx_antenna" : "downlink.rx_antenna") || "",
      editor.value(props.bs ? "uplink.rx_wire_format" : "downlink.rx_wire_format"),
    );
  }
  if (props.bs) for (let i = 0; i < Number(editor.value("sensing.rx_channel_count")); i++) sense();
  active.value = roles.value.findIndex((r) =>
    props.path === "sensing_rx"
      ? r.key === "sense"
      : props.path === "radio_tx"
        ? r.direction === "tx"
        : r.direction === "rx" && !r.sensing,
  );
}
const clocks = omni ? ["internal", "external"] : ["internal", "external", "gpsdo"];
const times = omni ? ["internal", "external", "sync", "none"] : clocks;
function sourcesFor(role?: Role) {
  const read = editor.radioSource;
  const shared = read("clock_source", "internal");
  const time = read("time_source");
  let clock = props.bs ? read("tx_clock_source") || shared : shared;
  let pps = props.bs ? read("tx_time_source") || time || clock : time || "internal";
  if (role?.key === "uplink.rx_channel") {
    clock = read("uplink.rx_clock_source") || clock;
    pps = read("uplink.rx_time_source") || pps;
  } else if (role?.sensing) {
    clock = role.sensing.clock_source || read("sensing.rx_clock_source") || shared;
    pps = role.sensing.time_source || read("sensing.rx_time_source") || time || clock;
  }
  return {
    clock: clock === "" || clocks.includes(clock) ? clock : "internal",
    time: times.includes(pps) ? pps : "internal",
  };
}
const network = (d: Device) => ["X310", "Ethernet"].includes(d.model);
const deviceName = (d: Device) => d.serial || d.addr || d.model;
function resize(d: Device, dir: "rx" | "tx", count: number) {
  d[dir] = Array.from({ length: count }, () =>
    omni ? (dir === "tx" ? [] : ["RX"]) : dir === "tx" ? ["TX/RX"] : ["TX/RX", "RX2", "RX1"],
  );
}
let nextId = 0;
function manualDevice(args = "", source?: Device, role?: Role) {
  const v = argsOf(args);
  const model = omni
    ? "OmniCore SDR"
    : source?.addr || v.addr
      ? source && source.model !== "X310"
        ? "Ethernet"
        : "X310"
      : v.type === "b200" || /^B2/.test(source?.model || "")
        ? "B210"
        : v.serial || source?.serial
          ? "USB"
          : "X310";
  const d: Device = {
    ...(source ? { clock: source.clock, time: source.time } : sourcesFor(role)),
    id: "manual-" + ++nextId,
    model,
    serial: source?.serial || v.serial || "",
    addr: omni ? "" : source?.addr || v.addr || "",
    mgmt: omni ? "" : source?.mgmt || v.mgmt_addr || "",
    extras: args
      .split(",")
      .map((x) => x.trim())
      .filter(
        (x) =>
          x &&
          !/^(serial|addr|mgmt_addr|rx_mask|tx_mask|mcs|sync_mode)\s*=/.test(x) &&
          !/^type\s*=\s*b200$/.test(x),
      )
      .join(", "),
  };
  for (const dir of ["rx", "tx"] as const) resize(d, dir, 2);
  devices.value.push(d);
  return d;
}
function configureOffline() {
  if (offline.value) return;
  const sources = devices.value;
  devices.value = [];
  offline.value = true;
  error.value = "";
  const byAddress = new Map<string, Device>();
  for (const r of roles.value) {
    const source = sources.find((d) => d.id === r.device);
    const v = argsOf(r.args);
    const key = source?.id || v.addr || v.serial || v.type || "shared";
    const d = byAddress.get(key) || manualDevice(r.args, source, r);
    byAddress.set(key, d);
    r.device = d.id;
    if (!omni && r.channel >= d[r.direction]!.length && r.channel < 8) resize(d, r.direction, r.channel + 1);
  }
}
function remove(d: Device) {
  devices.value = devices.value.filter((x) => x.id !== d.id);
  for (const r of roles.value) if (r.device === d.id) r.device = "";
}
function changeModel(d: Device) {
  d.extras = "";
  d.serial = "";
  d.addr = "";
  d.mgmt = "";
  for (const dir of ["rx", "tx"] as const) resize(d, dir, 2);
}
function ipv4(text: string) {
  const parts = text.split(".");
  return parts.length === 4 && parts.every((x) => /^(0|[1-9]\d{0,2})$/.test(x) && Number(x) <= 255);
}
async function scan(d?: Device) {
  busy.value = true;
  error.value = "";
  try {
    const r = await fetch("/api/radios", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ backend: props.backend, device: d?.id }),
    });
    const result = await r.json();
    if (r.status === 401 || r.status === 403) {
      error.value = result.error || r.statusText;
      return;
    }
    if (!r.ok || !result.devices?.length) {
      configureOffline();
      return;
    }
    if (d) Object.assign(d, result.devices[0]);
    else {
      const previous = devices.value;
      for (const role of roles.value) if (board(role)) role.args = generated(role.device);
      offline.value = false;
      devices.value = result.devices;
      for (const role of roles.value) role.device = match(role.args)?.id || "";
      for (const dev of devices.value) {
        const old = previous.find((d) =>
          d.addr ? d.addr === dev.addr : d.serial && d.serial === dev.serial,
        );
        Object.assign(
          dev,
          old
            ? { clock: old.clock, time: old.time }
            : sourcesFor(roles.value.find((r) => r.device === dev.id)),
        );
      }
    }
  } catch {
    configureOffline();
  } finally {
    busy.value = false;
  }
}
function show() {
  if (dialog.value?.open) return;
  if (busy.value) {
    dialog.value?.showModal();
    return;
  }
  dialog.value?.showModal();
  offline.value = false;
  devices.value = [];
  reset();
  scan();
}

function assign(d: Device, i: number) {
  const r = current.value;
  r.device = d.id;
  r.channel = i;
  if (!props.bs) roles.value.forEach((x) => (x.device = d.id));
  for (const x of roles.value.filter((x) => x.device === d.id && x.direction === "rx")) {
    if (x.key === "uplink.rx_channel" && !x.antenna) continue;
    if (!antennas(x).includes(x.antenna))
      x.antenna = antennas(x).includes("RX2") ? "RX2" : antennas(x)[0] || "";
  }
}
function setFormat(format: string) {
  for (const role of roles.value)
    if (role === current.value || (omni && role.device && role.device === current.value.device)) {
      role.format = format;
      role.changedFormat = true;
    }
}
function generated(id: string) {
  const dev = devices.value.find((d) => d.id === id)!;
  const uses = roles.value.filter((r) => r.device === id);
  const old =
    uses.find((r) => match(r.args)?.id === id)?.args ||
    uses.find((r) => !dev.addr && /^type=b200(,|$)/.test(r.args) && /^B2/i.test(dev.model))?.args ||
    "";
  const opts = argsOf(old);
  if (omni) {
    const mask = (dir: string) =>
      uses.some((r) => r.format === "sc8")
        ? 3
        : uses.filter((r) => r.direction === dir).reduce((m, r) => m | (1 << r.channel), 0) || 1;
    return [
      ...(dev.serial ? ["serial=" + dev.serial] : []),
      "rx_mask=" + mask("rx"),
      "tx_mask=" + mask("tx"),
      ...(props.bs && mapped.value.length > 1 && id === roles.value[0].device && sync.value
        ? ["sync_mode=" + sync.value, "mcs=" + Number(mcs.value)]
        : []),
    ].join(",");
  }
  if (offline.value) {
    return [
      network(dev) && dev.addr ? "addr=" + dev.addr : "",
      network(dev) && dev.mgmt ? "mgmt_addr=" + dev.mgmt : "",
      dev.model === "B210" ? "type=b200" : "",
      dev.serial ? "serial=" + dev.serial : "",
      dev.extras,
    ]
      .filter(Boolean)
      .join(", ");
  }
  const parts = old
    .split(",")
    .map((x) => x.trim())
    .filter((x) => x && !/^(serial|addr|type|rx_mask|tx_mask|mcs|sync_mode)\s*=/.test(x));
  if (dev.mgmt && !opts.mgmt_addr) parts.push("mgmt_addr=" + dev.mgmt);
  return [dev.addr ? "addr=" + dev.addr : "serial=" + dev.serial, ...parts].join(", ");
}
const mapped = computed(() => devices.value.filter((d) => roles.value.some((r) => r.device === d.id)));
const issue = computed(() => {
  const seen = new Set<string>();
  for (const r of roles.value) {
    if (r.sensing && (!Number.isFinite(r.sensing.rx_gain) || !Number.isInteger(r.sensing.alignment)))
      return t("Check gain and alignment", "请核对增益与对齐偏移") + " · " + r.name;
    // Keep an existing port when only changing references on a known radio.
    const existing = !r.added && board(r) && !ports(r) && match(r.args)?.id === r.device;
    if (!existing && !ports(r)?.[r.channel]) return t("Select a port for ", "请选择端口 · ") + r.name;
    const k = [r.device, r.direction, r.channel].join("/");
    if (seen.has(k)) return t("Port already assigned", "端口重复分配") + " · " + r.name;
    seen.add(k);
    if (r.antenna && antennas(r).length && !antennas(r).includes(r.antenna))
      return t("Reselect antenna", "请重选天线") + " · " + r.name;
  }
  const occupied = new Set<string>();
  for (const d of mapped.value) {
    if (offline.value) {
      if (d.extras && /(^|,)\s*(serial|addr|mgmt_addr)\s*=/.test(d.extras))
        return t("Use the address and serial fields", "请在上方填写地址和序列号");
      if (d.serial && !/^[A-Za-z0-9_.-]+$/.test(d.serial)) return t("Check serial number", "请核对序列号");
      if (network(d) && ((!d.serial && !d.addr) || (d.addr && !ipv4(d.addr)) || (d.mgmt && !ipv4(d.mgmt))))
        return t("Enter a valid device IP or serial", "请填写有效的设备 IP 或序列号");
      if (!network(d) && !d.serial && (mapped.value.length > 1 || d.model === "USB"))
        return t("Enter a serial for each device", "请填写各设备的序列号");
      for (const key of [d.addr, d.serial].filter(Boolean) as string[]) {
        if (occupied.has(key)) return t("Duplicate device address or serial", "设备地址或序列号重复");
        occupied.add(key);
      }
    }
    const group = roles.value.filter((r) => r.device === d.id);
    if (omni && new Set(group.map((r) => r.format)).size > 1)
      return t("Match USB wire formats on this board", "同一块板的 USB 位宽需一致");
    if (
      omni &&
      editor.value("duplex_mode") === "fdd" &&
      group.some((r) => r.key === "uplink.rx_channel") &&
      group.some((r) => r.key === "sense")
    )
      return t("Use separate devices for FDD RX and sensing", "FDD 异频上行和感知接收需分配到不同板卡");
  }
  return "";
});
function apply() {
  if (issue.value) return;
  const base = roles.value[0].device;
  const primary = board(roles.value[0])!;
  const values: Record<string, any> = {
    device_args: generated(base),
    clock_source: primary.clock,
    time_source: primary.time,
  };
  const channels = [];
  if (props.bs) {
    values.tx_device_args = "";
    values.tx_clock_source = "";
    values.tx_time_source = "";
    values["sensing.rx_clock_source"] = "";
    values["sensing.rx_time_source"] = "";
    values["sensing.rx_device_args"] = "";
    if (omni) values["sensing.joint_rx"] = false;
  }
  for (const r of roles.value) {
    if (r.changedFormat && r.key !== "sense")
      values[
        r.direction === "tx"
          ? "wire_format_tx"
          : props.bs
            ? "uplink.rx_wire_format"
            : "downlink.rx_wire_format"
      ] = r.format;
    const shared = r.device === base;
    const override = shared ? "" : generated(r.device);
    const device = board(r)!;
    const clock = shared ? "" : device.clock;
    const time = shared ? "" : device.time;
    if (r.key === "sense")
      channels.push({
        ...r.sensing,
        clock_source: clock,
        time_source: time,
        device_args: override,
        usrp_channel: r.channel,
        rx_antenna: r.antenna,
        ...(r.changedFormat ? { wire_format: r.format } : {}),
      });
    else {
      values[r.key] = r.channel;
      if (r.key === "uplink.rx_channel") {
        values["uplink.rx_antenna"] = r.antenna;
        values["uplink.rx_device_args"] = override;
        values["uplink.rx_clock_source"] = clock;
        values["uplink.rx_time_source"] = time;
      }
      if (r.key === "rx_channel") values["downlink.rx_antenna"] = r.antenna;
    }
  }
  if (props.bs) values["sensing.rx_channel_count"] = channels.length;
  try {
    editor.configureRadio(values, props.bs ? channels : null);
  } catch (e) {
    error.value = String(e);
    return;
  }
  dialog.value?.close();
}
</script>
<template>
  <Teleport to="#radioEntry">
    <button class="radio-entry" :aria-label="t('Devices & channels', '设备与通道')" @click="show">
      <span
        ><b>{{ t("Devices & channels", "设备与通道") }}</b
        ><small>{{
          inactive
            ? t("Configure while uplink is off", "上行未启用 · 预配置")
            : summary + " · " + t("Clock & time sources", "时钟源与时间源")
        }}</small></span
      ><span>↗</span>
    </button>
  </Teleport>
  <dialog class="devices" ref="dialog">
    <div class="st-caption">
      <strong>{{ omni ? "OmniCore SDR" : "UHD" }} · {{ t("Devices & channels", "设备与通道") }}</strong
      ><span class="st-space" /><button :disabled="busy" @click="scan()">
        ↻ {{ t("Discover", "重新探测") }}</button
      ><button @click="dialog?.close()">× {{ t("Close", "关闭") }}</button>
    </div>
    <div class="offline" v-if="offline">
      <strong>{{ t("Offline setup", "离线配置") }}</strong>
      <button v-if="bs" @click="manualDevice()">＋ {{ t("Add device", "添加设备") }}</button>
    </div>
    <button v-else-if="!busy" @click="configureOffline">{{ t("Configure offline", "手动离线配置") }}</button>
    <p>
      {{ t("Select a signal path, then choose its physical port.", "先选信号路径，再点设备上的物理端口。") }}
      <span v-if="!omni && !offline">{{
        t("Reading channels opens the radio briefly.", "读取通道会短暂打开设备。")
      }}</span>
    </p>
    <div class="mapping-grid">
      <section>
        <button
          v-for="(r, i) in roles"
          class="role"
          :aria-pressed="active === i"
          :class="{ current: i === active }"
          @click="active = i"
        >
          <b>{{ r.name }}</b
          ><small
            >{{ board(r) ? deviceName(board(r)!) : "—" }} · {{ r.direction.toUpperCase()
            }}{{ r.channel + (omni ? 1 : 0) }}</small
          >
        </button>
        <template v-if="bs"
          ><button :disabled="busy" :class="{ current: !current }" @click="sense">
            ＋ {{ t("Sensing RX", "感知接收") }}
          </button>
          <button
            v-if="roles.at(-1)?.key === 'sense'"
            :disabled="busy"
            @click="
              roles.pop();
              active = roles.findIndex((r) => r.key === 'sense');
            "
          >
            − {{ t("Last RX", "末路感知") }}
          </button></template
        >
      </section>
      <section>
        <article v-for="d in devices" :key="d.id">
          <div class="manual" v-if="offline">
            <b v-if="omni">OmniCore SDR</b>
            <label v-else
              >{{ t("Model", "设备型号")
              }}<select v-model="d.model" @change="changeModel(d)" aria-label="Model">
                <option>X310</option>
                <option>B210</option>
                <option value="Ethernet">{{ t("Other Ethernet", "其他网口设备") }}</option>
                <option value="USB">{{ t("Other USB", "其他 USB 设备") }}</option>
              </select></label
            >
            <label
              >{{ t("Serial", "序列号")
              }}<input
                aria-label="Serial"
                v-model.trim="d.serial"
                :placeholder="omni || d.model === 'B210' ? t('Auto', '自动选择') : ''"
            /></label>
            <template v-if="network(d)">
              <label
                >{{ t("Data IP", "数据 IP")
                }}<input aria-label="addr" v-model.trim="d.addr" placeholder="192.168.30.2"
              /></label>
              <label
                >{{ t("Management IP", "管理 IP")
                }}<input aria-label="mgmt_addr" v-model.trim="d.mgmt" :placeholder="t('Optional', '可选')"
              /></label>
            </template>
            <template v-if="!omni">
              <label v-for="dir in ['tx', 'rx'] as const"
                >{{ dir.toUpperCase() }} {{ t("ports", "通道数")
                }}<select
                  :aria-label="dir + ' count'"
                  :value="d[dir]?.length"
                  @change="resize(d, dir, Number(($event.target as HTMLSelectElement).value))"
                >
                  <option v-for="n in d.model === 'B210' ? 2 : 8">{{ n }}</option>
                </select></label
              >
              <label class="extras"
                >{{ t("Additional arguments", "附加参数")
                }}<input aria-label="Extra args" v-model.trim="d.extras"
              /></label>
            </template>
            <button v-if="devices.length > 1" @click="remove(d)">{{ t("Remove device", "移除设备") }}</button>
          </div>
          <template v-else
            ><b>{{ d.model }}</b> · {{ d.serial }} {{ d.addr }}</template
          >
          <div class="manual sources">
            <label
              >{{ t("Clock source", "时钟源")
              }}<select aria-label="Clock source" v-model="d.clock">
                <option v-if="d.clock === ''" value="">{{ t("Device default", "设备默认") }}</option>
                <option v-for="value in clocks" :value="value">{{ value }}</option>
              </select></label
            >
            <label
              >{{ t("Time source", "时间源")
              }}<select aria-label="Time source" v-model="d.time">
                <option v-for="value in times" :value="value">{{ value }}</option>
              </select></label
            >
          </div>
          <button v-if="!d.rx" class="current" :disabled="busy" @click="scan(d)">
            {{ t("Read channels", "读取通道") }}
          </button>
          <template v-else>
            <div class="ports" v-for="dir in ['tx', 'rx'] as const">
              <button
                v-for="(a, i) in d[dir]"
                :disabled="current?.direction !== dir"
                :class="{
                  current: current?.device === d.id && current.direction === dir && current.channel === i,
                }"
                @click="assign(d, i)"
              >
                <strong>{{ dir.toUpperCase() }}{{ i + (omni ? 1 : 0) }}</strong
                ><small>{{ a.join(" · ") }}</small>
                <small>{{
                  roles
                    .filter((r) => r.device === d.id && r.direction === dir && r.channel === i)
                    .map((x) => x.name)
                    .join(" / ")
                }}</small>
              </button>
            </div>
          </template>
        </article>
        <p v-if="busy">{{ t("Detecting…", "正在探测…") }}</p>
        <div class="manual sources">
          <label v-if="current"
            >{{ t("Wire format", "传输格式") }}
            <select
              aria-label="Wire format"
              :value="current.format"
              @change="setFormat(($event.target as HTMLSelectElement).value)"
            >
              <option>sc16</option>
              <option>sc8</option>
            </select></label
          >
          <label v-if="current?.direction === 'rx' && antennas(current).length"
            >{{ t("Antenna", "天线") }}
            <select v-model="current.antenna" aria-label="RX antenna">
              <option v-if="current.key === 'uplink.rx_channel' && !omni" value="">
                {{ t("Device default", "设备默认") }}
              </option>
              <option v-for="a in antennas(current)">{{ a }}</option>
            </select></label
          >
        </div>
        <div class="manual sources" v-if="current?.sensing">
          <label
            >{{ t("RX gain (dB)", "接收增益 (dB)")
            }}<input type="number" step="any" aria-label="RX gain" v-model.number="current.sensing.rx_gain"
          /></label>
          <label
            >{{ t("Alignment (samples)", "对齐偏移（采样点）")
            }}<input type="number" aria-label="Alignment" v-model.number="current.sensing.alignment"
          /></label>
          <label class="extras delay"
            ><input type="checkbox" v-model="current.sensing.enable_system_delay_estimation" />{{
              t("Estimate system delay only", "仅估计系统时延")
            }}</label
          >
        </div>
      </section>
    </div>
    <div v-if="omni && bs && mapped.length > 1">
      <label
        >{{ t("TX board synchronization", "发射板同步") }}
        <select v-model="sync">
          <option value="">—</option>
          <option>chain</option>
          <option>common</option>
        </select></label
      ><label v-if="sync"><input type="checkbox" v-model="mcs" /> MCS</label>
    </div>
    <p role="alert" v-if="error">{{ error }}</p>
    <div v-for="d in mapped" :key="d.id">
      <small>{{ d.model }} · {{ offline ? d.addr || d.serial || t("Automatic", "自动选择") : d.id }}</small
      ><code>{{ generated(d.id) }}</code>
    </div>
    <div class="st-caption">
      <span>{{ issue }}</span
      ><span class="st-space" /><button class="current" :disabled="busy || !!issue" @click="apply">
        {{ t("Update YAML draft", "写入 YAML 草稿") }}
      </button>
    </div>
  </dialog>
</template>
<style scoped>
.devices {
  width: min(880px, 94vw);
  background: var(--paper);
  color: var(--text-color);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 22px;
  max-height: 90vh;
}
.devices::backdrop {
  background: #11182788;
}
.mapping-grid {
  display: grid;
  grid-template-columns: minmax(185px, 1fr) 2fr;
  gap: 14px;
}
article,
.devices code {
  display: block;
  border-radius: 10px;
  background: var(--surface-alt);
  padding: 14px;
  margin: 8px 0;
  overflow-wrap: anywhere;
}
#studio .role,
#studio .ports button {
  border: 1px solid var(--line);
  margin: 5px 0;
  text-align: left;
}
#studio .role {
  width: 100%;
}
.ports {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
#studio .ports button {
  flex: 1;
  min-width: 90px;
  background: var(--paper);
}
#studio .ports button.current {
  background: var(--primary-soft);
  border-color: var(--primary-color);
}
small {
  display: block;
  margin: 4px 0;
  color: var(--muted-color);
}
[role="alert"] {
  color: var(--err);
}
.offline {
  display: flex;
  align-items: center;
  gap: 12px;
  color: var(--primary-strong);
}
.manual {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  align-items: end;
  margin-bottom: 10px;
}
.manual label {
  display: grid;
  gap: 4px;
  font-size: 13px;
}
#studio .manual input,
#studio .manual select {
  width: 100%;
  min-width: 0;
  max-width: none;
}
.extras {
  grid-column: 1/-1;
}
@media (max-width: 720px) {
  .mapping-grid {
    grid-template-columns: 1fr;
  }
}
.radio-entry {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  text-align: left;
  cursor: pointer;
  padding: 12px 16px;
  margin-bottom: 10px;
  color: var(--primary-strong);
  background: var(--primary-soft);
  border: 1px solid var(--line);
  border-radius: 10px;
  font: inherit;
}
.radio-entry:hover {
  border-color: var(--primary-color);
}
.sources {
  margin-top: 12px;
}
#studio .manual .delay {
  display: flex;
  align-items: center;
}
#studio .manual .delay input {
  width: auto;
}
</style>
