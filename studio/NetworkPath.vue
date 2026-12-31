<script setup lang="ts">
import { editor } from "./editor.js";
import { usesNetwork } from "./placement";
import { computed, onMounted, ref, watch } from "vue";
const props = defineProps<{ zh: boolean }>();
const emit = defineEmits<{ connection: [status: any]; change: []; busy: [busy: boolean] }>();
const t = (en: string, cn: string) => (props.zh ? cn : en);
const side = editor.state().tab;
const radio = editor.value("radio_backend") || "uhd";
const uhd = ["bs", "ue"].includes(side) && radio === "uhd";
type Device = { key: string; value: string };
type Port = { bdf: string; name: string; driver: string; mac: string; ipv4_cidrs: string[]; state: string };
const targets = ref<Device[]>(uhd ? editor.deviceArgs() : []);
const activeTargets = computed(() =>
  targets.value.filter(({ key }) => {
    if (key === "uplink.rx_device_args" && !editor.value("uplink.enabled")) return false;
    if (key === "sensing.rx_device_args" && !editor.channels().length) return false;
    return usesNetwork(effective(key));
  }),
);
const target = ref(
  activeTargets.value.find((x) => x.value.trim())?.key || activeTargets.value[0]?.key || "device_args",
);
const current = computed(() => targets.value.find((x) => x.key === target.value));
function fallback(key: string): string {
  if (key === "device_args") return "";
  if (key === "uplink.rx_device_args") return effective("tx_device_args");
  if (key.startsWith("sensing.rx_channels")) return effective("sensing.rx_device_args");
  return effective("device_args");
}
function effective(key: string): string {
  return targets.value.find((x) => x.key === key)?.value.trim() || fallback(key);
}
const args = computed(() => effective(target.value));
const argList = computed(() =>
  args.value
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean),
);
const addr = computed(
  () =>
    argList.value
      .find((x) => /^addr\s*=/.test(x))
      ?.split("=")[1]
      .trim() || "",
);
// X300 discovery checks key presence, so remove even use_dpdk=0 on the kernel path.
const isFlag = (x: string) => /^use_dpdk(\s*=|$)/.test(x.trim());
const usesDpdk = computed(() => argList.value.some(isFlag));
const dpdk = ref(usesDpdk.value);
const edited = computed(() => {
  const clean = args.value
    .split(",")
    .filter((x) => !isFlag(x))
    .join(",")
    .trim();
  if (!dpdk.value) return clean;
  if (argList.value.filter(isFlag).join() === "use_dpdk=1") return args.value;
  return clean ? clean + ", use_dpdk=1" : "use_dpdk=1";
});
const ports = ref<Port[]>([]),
  selected = ref(""),
  route = ref("");
const port = computed(() => ports.value.find((p) => p.bdf + "@" + p.name === selected.value));
const vfio = computed(() => port.value?.driver === "vfio-pci");
const mlx = computed(() => port.value?.driver === "mlx5_core");
const switching = computed(() => !!port.value && !mlx.value && dpdk.value !== vfio.value);
const busy = ref(false),
  connected = ref(false),
  error = ref(""),
  message = ref("");
const backups = ref<Record<string, any>>({}),
  backup = computed(() => backups.value[port.value?.bdf || ""]),
  settings = ref<Record<string, Record<string, string>>>({});
const preview = ref<any>(),
  form = ref<Record<string, string>>({});
const fieldLabels = computed<Record<string, string>>(() => ({
  mac: "MAC",
  ipv4: t("Host IPv4 / prefix", "主机 IPv4 / 前缀长度"),
  main: t("Main CPU", "主核"),
  worker: t("Polling CPU", "轮询核"),
  mbufs: "mbufs",
  descriptors: t("Ring descriptors", "环形队列描述符"),
}));
const sameBackup = computed(
  () => !!backup.value && backup.value.bdf === port.value?.bdf && backup.value.changes?.[0]?.key === "driver",
);
function fill() {
  const p = port.value;
  const mac = p?.mac || "";
  const global = settings.value["use_dpdk=1"] || {};
  const nic = settings.value["dpdk_mac=" + mac] || {};
  form.value = {
    mac,
    ipv4: nic.dpdk_ipv4 || p?.ipv4_cidrs[0] || "",
    main: global.dpdk_main_lcore || "",
    worker: nic.dpdk_lcore || "",
    mbufs: global.dpdk_num_mbufs || "16383",
    descriptors: nic.dpdk_num_desc || "1024",
  };
}
async function api(path: string, payload?: any) {
  const r = await fetch(
    "/api/" + path,
    payload
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }
      : {},
  );
  const data = await r.json();
  if (!r.ok || data.ok === false) throw Error(data.error || r.statusText);
  return data;
}
function clear() {
  error.value = "";
  message.value = "";
  preview.value = undefined;
}
watch([target, dpdk, selected, form], clear, { deep: true, flush: "sync" });
watch(selected, fill);
watch(busy, (value) => emit("busy", value), { flush: "sync" });
async function lookup(selectPort = false) {
  const requested = addr.value;
  route.value = "";
  if (/^\d+\.\d+\.\d+\.\d+$/.test(requested)) {
    const result = await api("radio-route?addr=" + encodeURIComponent(requested)).catch(() => null);
    if (requested === addr.value) {
      route.value = result?.interface || "";
      const match = ports.value.find((p) => p.name === route.value);
      if (selectPort && match) selected.value = match.bdf + "@" + match.name;
    }
  }
}
watch(target, () => {
  dpdk.value = usesDpdk.value;
  selected.value = "";
  lookup(true);
});
async function refresh() {
  const previous = port.value?.bdf;
  const [h, status] = await Promise.all([
    api("hardware"),
    api("tuning", { action: "status" }).catch(() => null),
    lookup(),
  ]);
  connected.value = !!status;
  emit("connection", status);
  backups.value =
    status?.drivers ?? (status?.transaction ? { [status.transaction.bdf]: status.transaction } : {});
  settings.value = Object.keys(h.network.studio_uhd || {}).length
    ? h.network.studio_uhd
    : h.network.uhd || {};
  const list: Port[] = h.ports.filter((p: Port) => p.bdf);
  for (const dev of h.pci) {
    if (dev.kind !== "NIC" || dev.driver !== "vfio-pci" || list.some((x) => x.bdf === dev.bdf)) continue;
    const saved = backups.value[dev.bdf];
    list.push({
      bdf: dev.bdf,
      name: saved?.iface || "VFIO",
      mac: saved?.network?.mac || "",
      driver: dev.driver,
      ipv4_cidrs: [],
      state: "VFIO",
    });
  }
  ports.value = list;
  const match = list.find((p) => p.bdf === previous) || list.find((p) => p.name === route.value);
  selected.value = match ? match.bdf + "@" + match.name : "";
  fill();
}
async function load() {
  busy.value = true;
  clear();
  try {
    await refresh();
  } catch (e) {
    error.value = String(e);
  } finally {
    busy.value = false;
  }
}
onMounted(load);
function patch(inherit = false) {
  if (!current.value || !uhd || !args.value) return;
  editor.setDeviceArgs(target.value, inherit ? "" : edited.value);
  emit("change");
  targets.value = editor.deviceArgs();
  if (inherit) {
    dpdk.value = usesDpdk.value;
    selected.value = "";
    lookup(true);
  }
  message.value = t("Draft updated. Save the YAML before starting.", "已写入草稿。启动前请保存 YAML。");
}
async function operate(kind: "driver" | "uhd", apply = false) {
  const p = port.value;
  if (!p) return;
  const restoring = kind === "driver" && !dpdk.value;
  const action =
    kind === "uhd"
      ? apply
        ? "uhd-save"
        : "uhd-preview"
      : restoring
        ? apply
          ? "driver-restore"
          : "driver-restore-preview"
        : apply
          ? "apply"
          : "preview";
  const expected = preview.value?.data;
  busy.value = true;
  clear();
  try {
    const data = await api("tuning", {
      action,
      bdf: p.bdf,
      values: kind === "uhd" ? { ...form.value, addr: addr.value } : { driver: "vfio-pci" },
      expected,
    });
    if (!apply) {
      preview.value = { kind, data };
      return;
    }
    if (data.failed?.length) throw Error(data.failed.join(" · "));
    if (kind === "driver") {
      const original = { ...form.value };
      await refresh();
      if (original.mac === port.value?.mac) form.value = original;
      message.value =
        t("Driver verified", "驱动已核对") + " · " + p.bdf + " · " + (port.value?.driver || "?");
    } else {
      message.value = t("Saved studio-uhd.conf.", "已保存 studio-uhd.conf。");
    }
  } catch (e) {
    error.value = String(e);
  } finally {
    busy.value = false;
  }
}
</script>
<template>
  <fieldset class="nic" :disabled="busy">
    <div class="choices">
      <label
        >{{ t("Host data port", "本机数据口") }}
        <select aria-label="NIC" v-model="selected">
          <option value="">
            {{ ports.length ? t("Select port", "选择网口") : t("No PCI network ports", "未检测到 PCI 网口") }}
          </option>
          <option v-for="p in ports" :key="p.bdf + p.name" :value="p.bdf + '@' + p.name">
            {{ p.name }} · {{ p.bdf }} · {{ p.driver }}
          </option>
        </select>
      </label>
      <label v-if="uhd"
        >{{ side.toUpperCase() }} · {{ t("UHD device", "UHD 设备") }}
        <select aria-label="UHD device" v-model="target">
          <option v-for="item in activeTargets" :key="item.key" :value="item.key">
            {{ item.key }} {{ !item.value && fallback(item.key) ? t("(inherited)", "（继承）") : "" }}
          </option>
        </select>
      </label>
      <button @click="load">↻ {{ t("Refresh", "刷新") }}</button>
    </div>
    <p v-if="port">
      {{ t("Current driver", "当前驱动") }} <strong>{{ port.driver }}</strong> · {{ port.mac || "—" }} ·
      {{ port.ipv4_cidrs.join(" ") || "—" }} · {{ port.state }}
    </p>
    <p v-if="uhd" class="current-path">
      {{ t("UHD draft", "UHD 草稿") }} ·
      {{ usesDpdk ? "DPDK" : t("Linux network stack", "Linux 内核协议栈") }} · addr={{ addr || "—" }} ·
      {{ t("Kernel route", "内核路由") }} → {{ route || "—" }}
    </p>
    <p v-else>
      {{
        t(
          "For UHD device arguments, choose a BS or UE with the UHD radio backend.",
          "要设置 UHD 设备参数，请先在 BS 或 UE 的射频与采样中选择 UHD。",
        )
      }}
    </p>
    <div class="modes">
      <button :class="{ current: !dpdk }" :aria-pressed="!dpdk" @click="dpdk = false">
        <strong>{{ t("Linux network stack", "Linux 内核协议栈") }}</strong>
        <small>{{
          t("Kernel driver · route to the radio by IP", "内核驱动 · 由系统路由选择到设备的网口")
        }}</small>
      </button>
      <button :class="{ current: dpdk }" :aria-pressed="dpdk" @click="dpdk = true">
        <strong>UHD DPDK</strong>
        <small>{{
          t("Userspace I/O · match host MAC and subnet", "用户态收发 · 按本机 MAC 和数据网段匹配")
        }}</small>
      </button>
    </div>
    <p>
      {{
        t(
          "These modes apply to radio samples. Application UDP and ZMQ still use Linux networking.",
          "这两种路径用于射频采样。业务 UDP 和 ZMQ 仍走内核协议栈。",
        )
      }}
    </p>
    <section v-if="port">
      <strong
        >{{ t("Port driver", "网口驱动") }} · {{ port.driver }}
        {{
          switching ? " → " + (dpdk ? "vfio-pci" : sameBackup ? backup.changes[0].before : "?") : ""
        }}</strong
      >
      <p v-if="mlx">
        {{
          t(
            "Keep mlx5_core for both paths. Choose the transport in the UHD arguments.",
            "两种路径均保留 mlx5_core，由 UHD 设备参数选择传输方式。",
          )
        }}
      </p>
      <p v-else-if="switching && dpdk">
        {{
          t(
            "Stop users of this port first. VFIO requires an idle data port with no carrier or IP and a dedicated IOMMU group. Management ports are protected.",
            "先停止占用该口的程序。切换 VFIO 要求数据口无载波、无 IP 地址、独占 IOMMU 组，管理口受保护。",
          )
        }}
      </p>
      <p v-else-if="switching && !sameBackup">
        {{
          t(
            "No matching Studio driver backup for this PCI address.",
            "此 PCI 地址没有匹配的 Studio 驱动备份。",
          )
        }}
      </p>
      <p v-if="switching && !connected" class="notice">
        {{ t("Driver changes are in preview mode.", "当前仅能预览驱动变更。") }}
      </p>
      <template v-if="switching && (dpdk || sameBackup)">
        <button @click="operate('driver')">{{ t("Preview driver change", "预览驱动变更") }}</button>
        <button
          class="current"
          :disabled="!connected || preview?.kind !== 'driver' || preview.data.readonly"
          @click="operate('driver', true)"
        >
          {{ dpdk ? t("Bind VFIO", "绑定 VFIO") : t("Restore kernel driver", "恢复内核驱动") }}
        </button>
        <p v-if="preview?.kind === 'driver'">
          {{ port.bdf }} · {{ preview.data.iface }} · {{ preview.data.network.mac }} · MTU
          {{ preview.data.network.mtu }} ·
          {{ t("Verify the selected port before applying.", "应用前请核对所选端口。") }}
        </p>
      </template>
      <p v-if="!dpdk && route && route !== port.name" class="notice">
        {{
          t(
            "The current kernel route uses another port. Check the host addresses and routes.",
            "当前内核路由经过其他端口，请核对主机地址和路由。",
          )
        }}
      </p>
    </section>
    <section v-if="dpdk && port">
      <strong>studio-uhd.conf · {{ t("Host NIC settings", "本机网卡参数") }}</strong>
      <div class="fields">
        <label v-for="(label, k) in fieldLabels" :key="k"
          >{{ label }}
          <input
            v-model="form[k]"
            :aria-label="String(k)"
            :readonly="k === 'mac' && !!port.mac"
            :placeholder="k === 'ipv4' ? '192.168.10.1/24' : ''"
          />
        </label>
      </div>
      <button @click="operate('uhd')">{{ t("Preview UHD", "预览 UHD") }}</button>
      <button class="current" :disabled="preview?.kind !== 'uhd'" @click="operate('uhd', true)">
        {{ t("Save UHD", "保存 UHD") }}
      </button>
      <pre v-if="preview?.kind === 'uhd'">{{ preview.data.content }}</pre>
    </section>
    <section v-if="uhd">
      <strong>{{ t("Device arguments on the next start", "下次启动的设备参数") }} · {{ target }}</strong>
      <p v-if="!addr" class="notice">
        {{
          t(
            "Specify the radio data address (addr) in the device arguments.",
            "请先在设备参数中填写射频设备的数据地址 addr。",
          )
        }}
      </p>
      <p v-if="!current?.value && args">
        {{
          t(
            "Writing this draft creates an override using the inherited arguments.",
            "写入草稿将基于继承参数创建该设备的独立配置。",
          )
        }}
      </p>
      <code>{{ edited || "—" }}</code>
      <button
        class="current"
        :disabled="!current || !args || edited === args || (dpdk && !addr)"
        @click="patch()"
      >
        {{ t("Update YAML draft", "写入 YAML 草稿") }}
      </button>
      <button v-if="current?.value && fallback(target)" @click="patch(true)" :title="fallback(target)">
        {{ t("Use inherited arguments", "恢复继承参数") }}
      </button>
      <small v-if="dpdk">{{
        t(
          "Save YAML. Studio uses studio-uhd.conf by default. Keep management traffic on its original port.",
          "保存 YAML 后，启动时默认使用 studio-uhd.conf。管理连接保留原网口。",
        )
      }}</small>
    </section>
    <p v-if="busy">{{ t("Checking host…", "正在核对主机…") }}</p>
    <p role="alert" v-if="error">{{ error }}</p>
    <p role="status" v-if="message">{{ message }}</p>
  </fieldset>
</template>
<style scoped>
.nic {
  padding: 6px 10px;
  border: 0;
  min-width: 0;
  font-size: 14px;
}
.choices,
.modes,
.fields {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  align-items: end;
}
.choices {
  grid-template-columns: repeat(2, minmax(0, 1fr)) auto;
}
.fields {
  grid-template-columns: repeat(3, minmax(0, 1fr));
  margin: 12px auto;
}
.modes {
  align-items: stretch;
}
@media (max-width: 720px) {
  .choices,
  .modes,
  .fields {
    grid-template-columns: minmax(0, 1fr);
  }
}
#studio .nic select,
#studio .nic input {
  width: 100%;
  max-width: none;
}
.nic label,
.nic small {
  font-size: 13px;
  display: grid;
  gap: 5px;
  color: var(--muted-color);
}
#studio .modes button {
  border: 1px solid var(--line);
  text-align: left;
  padding: 14px;
}
#studio .modes button.current {
  border-color: var(--primary-color);
}
.nic small {
  margin-top: 6px;
}
.nic section {
  border-top: 1px solid var(--line);
  padding: 13px 0;
}
.nic p {
  margin: 10px 0;
  line-height: 1.45;
}
.nic code,
.nic pre {
  display: block;
  overflow: auto;
  padding: 10px;
  margin: 10px 0;
  background: var(--surface-alt);
  max-height: 180px;
  overflow-wrap: anywhere;
}
.nic .notice {
  color: var(--warn);
}
.nic [role="alert"] {
  color: var(--err);
}
.nic [role="status"] {
  color: var(--ok);
}
#studio .nic button:disabled {
  opacity: 0.5;
  cursor: default;
}
</style>
