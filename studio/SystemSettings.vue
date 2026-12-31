<script setup lang="ts">
import { editor } from "./editor.js";
import { computed, ref, watch } from "vue";
import NetworkPath from "./NetworkPath.vue";
import CpuMap from "./CpuMap.vue";
import { both, formatCpu, transport, useGrub, useSlice } from "./placement";
const emit = defineEmits<{ "network-change": []; tune: [] }>();
const props = defineProps<{ zh: boolean }>();
const t = (en: string, cn: string) => (props.zh ? cn : en);
const dialog = ref<HTMLDialogElement>(),
  session = ref(0),
  section = ref("runtime"),
  busy = ref(false);
const host = ref<any>({}),
  status = ref<any>(),
  path = ref(transport()),
  plan = ref<any>();
const bdf = ref(""),
  error = ref(""),
  preview = ref<any>(),
  output = ref<any>(),
  data = ref<Record<string, string>>({});
const ports = computed(() => (host.value.ports || []).filter((p: any) => p.bdf));
function union(rows: number[][]) {
  return formatCpu([...new Set(rows.flat())].sort((a, b) => a - b));
}
const queues = computed(() => {
  const ids = new Set(host.value.pci?.find((port: any) => port.bdf === bdf.value)?.irqs);
  return (host.value.irqs || []).filter(
    (q: any) => ids.has(q.irq) && /(?:TxRx|rx|tx|comp)[-_]?\d+/i.test(q.name.trim().split(/\s+/).pop()),
  );
});
const effective = computed(() => union(queues.value.map((q: any) => q.effective || [])));
function display(key: string, value: any) {
  if (key === "governor" && value && typeof value === "object")
    return [...new Set(Object.values(value))].join(" / ") || "—";
  if (Array.isArray(value) && key.includes(".")) return formatCpu(value) || t("All", "全部");
  if (key !== "irq" || !value || typeof value !== "object") return value ?? "—";
  return Array.isArray(value) ? formatCpu(value) : union(Object.values(value));
}
const sets: Record<string, string[]> = {
  runtime: ["governor", "rt_runtime", "sched_rr"],
  systemd: ["system.slice", "user.slice", "init.scope", "rt-workload.slice"],
  grub: ["isolcpus", "nohz_full", "rcu_nocbs"],
  kernel: ["rmem_max", "wmem_max", "netdev_max_backlog", "irqbalance", "mtu", "combined", "rx", "tx", "irq"],
  dpdk: ["hugepages"],
  network: [],
};
const tabs = computed<Record<string, string>>(() => ({
  ...(useSlice.value ? { systemd: "systemd" } : {}),
  ...(useGrub.value ? { grub: "GRUB" } : {}),
  runtime: t("Live settings", "运行设置"),
  ...(path.value.network ? { network: t("NIC data path", "网卡数据路径") } : {}),
  ...(path.value.kernel ? { kernel: t("Kernel NIC", "内核网卡") } : {}),
  ...(path.value.dpdk ? { dpdk: "DPDK" } : {}),
}));
const labels = computed<Record<string, string>>(() => ({
  governor: t("CPU frequency policy", "CPU 调频策略"),
  rt_runtime: t("Real-time budget · µs", "实时调度预算 · µs"),
  sched_rr: t("Round-robin quantum · ms", "轮转时间片 · ms"),
  rmem_max: t("Receive buffer · bytes", "接收缓冲上限 · 字节"),
  wmem_max: t("Send buffer · bytes", "发送缓冲上限 · 字节"),
  netdev_max_backlog: t("Receive backlog · packets", "接收积压上限 · 包"),
  hugepages: t("Hugepage count", "大页数量"),
  irqbalance: t("Automatic IRQ balance", "中断自动均衡"),
  mtu: "MTU",
  combined: t("Combined queues", "收发队列数"),
  rx: t("RX ring", "接收环深度"),
  tx: t("TX ring", "发送环深度"),
  irq: t("IRQ CPUs", "中断处理核"),
}));
const presets = computed<Record<string, string[]>>(() => ({
  irqbalance: ["active", "inactive"],
  governor: host.value.scheduling?.available || [],
}));
const current = computed<Record<string, any>>(() => {
  const h = host.value,
    n = h.network,
    port = ports.value.find((p: any) => p.bdf === bdf.value);
  return {
    ...h.scheduling,
    ...n?.buffers,
    irqbalance: n?.irqbalance,
    hugepages: n?.hugepages?.HugePages_Total,
    mtu: port?.mtu,
    combined: port?.options?.combined,
    rx: port?.options?.ring?.[0],
    tx: port?.options?.ring?.[1],
  };
});
const grub = computed(() => section.value === "grub");
const graphical = computed(() => grub.value || section.value === "systemd");
const values = computed(() =>
  Object.fromEntries(
    sets[section.value]
      .filter((k) => data.value[k]?.trim() || (grub.value && data.value[k] === ""))
      .map((k) => [k, data.value[k].trim()]),
  ),
);
const valid = computed(
  () =>
    Object.keys(values.value).length > 0 &&
    (!graphical.value || grub.value || !Object.values(data.value).includes("")),
);
const prefix = computed(() => (grub.value ? "grub-" : ""));
function invalidate() {
  preview.value = null;
  output.value = null;
  error.value = "";
}
watch([values, bdf], invalidate, { flush: "sync" });
function edit(k: string, v?: string) {
  if (v === undefined) delete data.value[k];
  else data.value[k] = v;
}
async function api(name: string, payload?: any) {
  const r = await fetch(
    "/api/" + name,
    payload
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }
      : {},
  );
  const v = await r.json();
  if (!r.ok || v.ok === false) throw Error(v.error || r.statusText);
  return v;
}
let revision = 0;
async function refresh() {
  const token = ++revision;
  const [h, s] = await Promise.all([api("hardware"), api("tuning", { action: "status" }).catch(() => null)]);
  if (token !== revision) return;
  host.value = h;
  status.value = s;
  if (!queues.value.length) delete data.value.irq;
  if (!ports.value.some((p: any) => p.bdf === bdf.value)) bdf.value = "";
}
let planRevision = 0;
async function reference() {
  const token = ++planRevision;
  plan.value = null;
  const side = editor.state().tab;
  if (!["bs", "ue"].includes(side)) return;
  const drafts = await editor.drafts(both.value);
  const options = await api("settings");
  const transportPath = transport(both.value);
  if (!transportPath.kernel) options.irq = "";
  if (!transportPath.dpdk) options.dpdk = "";
  const result = await api("allocate", { drafts, options, reference: true });
  if (token === planRevision) plan.value = { ...result, side };
}
function visit(tab: string) {
  path.value = transport();
  section.value = tabs.value[tab] ? tab : "runtime";
  data.value = {};
  invalidate();
  status.value = undefined;
  if (section.value === "network") revision++;
  else
    refresh().catch((e) => {
      status.value = null;
      error.value = String(e);
    });
  if (graphical.value) reference().catch((e) => (error.value = String(e)));
}
function show(page = "runtime") {
  session.value++;
  dialog.value?.showModal();
  visit(page);
}
defineExpose({ show });
async function send(action: string) {
  if (action.endsWith("restore")) {
    const summary = grub.value
      ? t("Restore GRUB?", "恢复 GRUB？")
      : [
          t(
            "Restore values from before Studio first changed each setting?",
            "恢复系统默认？以下参数将恢复至 Studio 首次修改前的值。",
          ),
          ...status.value.defaults.flatMap((r: any) =>
            r.changes.map((c: any) =>
              [r.iface, labels.value[c.key] || c.key, "→", display(c.key, c.before)]
                .filter(Boolean)
                .join(" "),
            ),
          ),
        ].join("\n");
    if (!window.confirm(summary)) return;
  }
  busy.value = true;
  error.value = "";
  try {
    const result = await api("tuning", {
      action,
      values: values.value,
      bdf: section.value === "kernel" ? bdf.value : "",
      expected: action === "restore" ? status.value.revision : preview.value,
    });
    preview.value = action.endsWith("preview") ? result : null;
    if (preview.value?.readonly) status.value = null;
    else if (preview.value && !status.value) await refresh();
    if (!preview.value) {
      if (!action.endsWith("status")) data.value = {};
      await refresh();
    }
    output.value = action === "apply" ? null : result;
  } catch (e) {
    error.value = String(e);
    preview.value = null;
    await refresh().catch(() => {
      status.value = null;
    });
  } finally {
    busy.value = false;
  }
}
const changes = computed(
  () =>
    output.value?.changes ||
    Object.entries(output.value?.target || {}).map(([key, target]) => ({
      key,
      before:
        (output.value.live || status.value?.live)?.[key] ??
        host.value.boot?.find((s: string) => s.startsWith(key + "="))?.slice(key.length + 1),
      target,
    })),
);
</script>
<template>
  <button @click="show()">{{ t("System", "系统设置") }}</button>
  <dialog class="system" ref="dialog" @cancel="busy && $event.preventDefault()">
    <div class="st-caption">
      <strong>{{ t("System", "系统设置") }}</strong
      ><span class="permission" :class="{ ready: !!status }" role="status">
        {{
          status === undefined
            ? t("Checking permissions…", "正在检查权限…")
            : status
              ? t("System tuning ready", "系统调优权限已就绪")
              : t("System tuning · preview only", "系统调优 · 仅预览")
        }} </span
      ><span class="st-space" /><button :disabled="busy" @click="dialog?.close()">
        {{ t("Close", "关闭") }}
      </button>
    </div>
    <div class="sys-grid">
      <aside>
        <b>{{ t("CPU isolation", "核心隔离") }}</b>
        <label
          ><input
            type="checkbox"
            :disabled="busy"
            v-model="useSlice"
            @change="visit(useSlice ? 'systemd' : 'runtime')"
          />systemd {{ t("CPU sets", "核集合") }}</label
        >
        <label
          ><input
            type="checkbox"
            :disabled="busy"
            v-model="useGrub"
            @change="visit(useGrub ? 'grub' : 'runtime')"
          />GRUB {{ t("Isolation", "启动隔离") }}</label
        >
        <small>{{ t("Settings", "设置分组") }}</small>
        <button
          v-for="(name, key) in tabs"
          :class="{ current: section === key }"
          :disabled="busy"
          @click="visit(String(key))"
        >
          {{ name }}
        </button>
      </aside>
      <main>
        <NetworkPath
          v-if="section === 'network'"
          :key="session"
          :zh="zh"
          @busy="busy = $event"
          @connection="status = $event"
          @change="
            path = transport();
            emit('network-change');
          "
        />
        <template v-else>
          <h3>{{ tabs[section] }}</h3>
          <fieldset :disabled="busy">
            <template v-if="graphical">
              <label
                ><input
                  type="checkbox"
                  v-model="both"
                  @change="
                    data = {};
                    reference().catch((e) => (error = String(e)));
                  "
                />BS + UE</label
              >
              <span v-if="plan">
                {{ both ? "BS + UE" : plan.side.toUpperCase() }} ·
                {{ t("Physical cores needed", "需隔离物理核") }} {{ plan.demand.length }} ·
                {{ t("Logical CPUs", "涉及逻辑核") }} {{ plan.isolated_cpus.length }}</span
              >
              <p v-if="plan?.shortage" role="alert">
                {{ t("Short by physical cores", "物理核缺口") }} {{ plan.shortage }} ·
                {{ t("Prioritizing sample I/O", "优先保障采样收发") }}
              </p>
              <strong v-if="grub">{{
                status?.pending
                  ? t("Pending reboot", "已写入，待重启")
                  : t("Effective after reboot", "重启后生效")
              }}</strong>
              <CpuMap
                :host="host"
                :fields="sets[section]"
                :data="data"
                :zh="zh"
                :saved="grub ? status?.expected : undefined"
                :plan="plan"
                @edit="edit"
              />
            </template>
            <template v-else>
              <p v-if="section === 'runtime'">
                {{ t("Scheduling for all data paths", "所有数据路径共用的调度参数") }}
              </p>
              <p v-if="section === 'dpdk'">
                {{ t("Free / total hugepages", "可用 / 总大页") }}　{{
                  host.network?.hugepages?.HugePages_Free
                }}
                / {{ host.network?.hugepages?.HugePages_Total }}　<button @click="visit('network')">
                  {{ t("MAC and polling CPUs", "配置 MAC 与轮询核") }}
                </button>
              </p>
              <label v-if="section === 'kernel'"
                >{{ t("Kernel NIC", "内核网卡")
                }}<select v-model="bdf" @change="data = {}">
                  <option value="">—</option>
                  <option v-for="p in ports" :value="p.bdf">
                    {{ p.name }} · {{ p.bdf }} · {{ p.driver }}
                  </option>
                </select></label
              >
              <div class="settings-fields">
                <label
                  v-for="k in sets[section].filter(
                    (k) => k !== 'irq' && (bdf || !['mtu', 'rx', 'tx', 'combined'].includes(k)),
                  )"
                  >{{ labels[k] }}
                  <strong class="live-value"
                    >{{ t("Current", "当前") }} · {{ display(k, current[k]) }}</strong
                  >
                  <select v-if="presets[k]" :aria-label="k" v-model="data[k]">
                    <option :value="undefined">{{ t("Unchanged", "保持不变") }}</option>
                    <option v-for="s in presets[k]">{{ s }}</option>
                  </select>
                  <input v-else :aria-label="k" v-model="data[k]" :placeholder="t('Unchanged', '保持不变')" />
                </label>
              </div>
              <template v-if="section === 'kernel' && bdf">
                <p v-if="!queues.length">
                  {{ t("No queue interrupts detected for this port", "此网口未检测到队列中断") }}
                </p>
                <template v-else>
                  <small>{{ t("Queue IRQs", "队列中断数") }} · {{ queues.length }}</small>
                  <CpuMap
                    :key="bdf"
                    irq="assign"
                    :host="host"
                    :zh="zh"
                    :fields="['irq']"
                    :data="data"
                    :effective="effective"
                    @edit="edit"
                  /> </template
              ></template>
            </template>
          </fieldset>
          <div class="st-caption">
            <button :disabled="busy || !valid" @click="send(prefix + 'preview')">
              {{ t("Preview", "预览") }}
            </button>
            <button
              class="current"
              :disabled="busy || !status || !preview || preview.readonly || (grub && !!status?.expected)"
              @click="send(prefix + 'apply')"
            >
              {{ t("Apply", "应用") }}
            </button>
            <button
              :disabled="busy || !(grub ? status?.expected : status?.defaults?.length)"
              @click="send(prefix + 'restore')"
            >
              {{ grub ? t("Restore GRUB", "恢复 GRUB") : t("Restore system defaults", "恢复系统默认") }}
            </button>
            <button
              :disabled="busy"
              @click="
                invalidate();
                refresh().catch((e) => (error = String(e)));
                if (graphical) reference().catch((e) => (error = String(e)));
              "
            >
              {{ t("Refresh", "刷新当前值") }}
            </button>
            <button
              v-if="graphical && plan"
              :disabled="busy"
              @click="
                dialog?.close();
                emit('tune');
              "
            >
              {{ t("Tune with live CPUs →", "按已生效的核心调优 →") }}
            </button>
          </div>
          <p v-if="error" role="alert">{{ error }}</p>
          <p v-if="output?.failed?.length">{{ output.failed.join(" · ") }}</p>
          <table v-if="changes.length">
            <thead>
              <tr>
                <th>{{ t("Setting", "参数") }}</th>
                <th>{{ t("Current", "当前") }}</th>
                <th>{{ t("Target", "目标") }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in changes">
                <td>{{ labels[row.key] || row.key }}</td>
                <td>{{ display(row.key, row.before) }}</td>
                <td>{{ display(row.key, row.target) }}</td>
              </tr>
            </tbody>
          </table>
          <details v-if="output">
            <summary>{{ t("Details", "查看详情") }}</summary>
            <pre>{{ JSON.stringify(output, null, 2) }}</pre>
          </details>
        </template>
      </main>
    </div>
  </dialog>
</template>
<style scoped>
.system {
  width: min(1200px, 96vw);
  max-height: 92vh;
  background: var(--paper);
  color: var(--text-color);
  border: 1px solid var(--line);
  border-radius: 14px;
}
.system::backdrop {
  background: #11182780;
}
.sys-grid {
  display: grid;
  grid-template-columns: 190px minmax(0, 1fr);
  gap: 18px;
  margin-top: 12px;
}
aside {
  display: flex;
  flex-direction: column;
  gap: 7px;
  background: var(--surface-alt);
  padding: 12px;
  border-radius: 10px;
}
aside small {
  color: var(--muted-color);
  margin: 8px 0;
}
aside label,
#studio aside button {
  text-align: left;
  font-size: 13px;
}
main,
fieldset {
  min-width: 0;
  border: none;
  padding: 0;
}
.live-value {
  color: var(--primary-color);
  overflow-wrap: anywhere;
}
.settings-fields {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(172px, 1fr));
  gap: 14px;
  margin: 22px 0;
}
.settings-fields label {
  display: grid;
  gap: 8px;
  font-size: 13px;
}
#studio .settings-fields input,
#studio .settings-fields select {
  width: 100%;
}
pre,
td {
  overflow-wrap: anywhere;
  white-space: pre-wrap;
  max-width: 320px;
}
pre {
  max-width: none;
  max-height: 25vh;
  overflow: auto;
}
td,
th {
  padding: 8px;
  text-align: left;
  border-bottom: 1px solid var(--line);
}
[role="alert"] {
  color: var(--err);
}
@media (max-width: 820px) {
  .sys-grid {
    grid-template-columns: 1fr;
  }
  aside {
    flex-flow: row wrap;
    align-items: center;
  }
}
.permission {
  font-size: 13px;
  padding: 4px 10px;
  background: var(--surface-alt);
  border-radius: 14px;
}
.permission.ready {
  color: var(--path-ref);
}
.permission:before {
  content: "●";
  margin-right: 6px;
}
</style>
