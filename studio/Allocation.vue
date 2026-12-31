<script setup lang="ts">
import { editor } from "./editor.js";
import CpuMap from "./CpuMap.vue";
import {
  both,
  transport,
  isolationName,
  formatCpu,
  useSlice,
  coreName,
  coreTypes,
  cpuName,
} from "./placement";
const path = ref(transport());
import { ref, reactive, computed } from "vue";
const props = defineProps<{ zh: boolean }>();
const t = (en: string, cn: string) => (props.zh ? cn : en);
defineEmits<{ network: [] }>();
const automatic = ref(false);
const panel = ref<HTMLDialogElement>(),
  pending = ref(false),
  error = ref(""),
  selected = ref("");
type Thread = {
  role: string;
  core: number;
  target: number;
  need: number;
  actual: number | null;
  running?: { policy: string; priority: number } | null;
  locked: boolean;
  issues: string[];
  yaml_path: string | null;
};
type Core = {
  id: number;
  rt: number | null;
  irq: "unassigned" | "idle" | "unknown" | "active";
  irq_count: number;
  numa: number;
  online: boolean;
  isolated: boolean | null;
  system_excluded: boolean | null;
  smt_quiet: boolean | null;
  siblings: number[] | null;
};
function evidence(c: Core) {
  return [
    [
      "systemd",
      c.system_excluded,
      t("System services, user sessions and init excluded", "系统服务、用户会话和 init 均已移出"),
    ],
    [t("Kernel", "内核"), c.isolated, t("Kernel CPU isolation active", "内核已启用 CPU 隔离")],
    ["SMT", c.smt_quiet, t("Sibling CPUs isolated or offline", "同物理核的其他逻辑核已隔离或离线")],
  ] as const;
}
function irqLabel(c: Core) {
  return {
    unassigned: t("None", "未分配"),
    idle: t("Idle", "空闲"),
    unknown: "?",
    active: t("Active", "活跃"),
  }[c.irq];
}
function rating(c: Core) {
  if (!c.online) return t("Offline", "离线");
  if (c.rt == null) return t("Outside CPU set", "不在核集合内");
  return isolationName(c.rt, props.zh);
}
function reservedLabel(key: string) {
  return (
    ({ system: t("System", "系统预留"), irq: "IRQ", dpdk: "DPDK" } as Record<string, string>)[key] || key
  );
}
type Result = {
  scoped: boolean;
  threads: Thread[];
  cores: Core[];
  devices: { bdf: string; kind: string; numa: number | null; ports?: string[]; driver?: string }[];
  errors: string[];
  reserved: Record<number, string>;
};
const result = ref<Result>();
const options = reactive({
  locks: {} as Record<string, number>,
  levels: {} as Record<string, number>,
  devices: { bs: "", ue: "" } as Record<string, string>,
  system: "",
  irq: "",
  dpdk: "",
});
function isolationGap(row: Thread) {
  const core = result.value?.cores.find((c) => c.id === row.target);
  if (!core || core.rt == null) return core ? rating(core) : t("CPU unavailable", "CPU 不可用");
  if (row.need < 2) return t("Auxiliary CPU", "辅助核");
  if (row.need === 2) return t("Requires systemd or kernel isolation", "需 systemd 或内核隔离");
  const missing = evidence(core)
    .filter(([, ok]) => !ok)
    .map(([name, ok]) => name + (ok == null ? " ?" : " ×"));
  return missing.join(" · ");
}
function issues(row: Thread) {
  const terms: Record<string, string> = {
    "shared core": "共享物理核",
    "reserved sibling": "同核资源已预留",
    unbound: "未绑定",
  };
  return row.issues.map((x) => (x === "RT" ? isolationGap(row) : props.zh ? terms[x] || x : x)).join(" · ");
}
const chosen = computed(() => result.value?.threads.find((x) => x.role === selected.value));
async function api(path: string, data?: any) {
  const r = await fetch(
    "/api/" + path,
    data
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }
      : {},
  );
  if (!r.ok) throw Error((await r.json()).error || r.statusText);
  return r.json();
}
async function plan(auto = automatic.value) {
  automatic.value = auto;
  pending.value = true;
  error.value = "";
  try {
    const drafts = await editor.drafts(both.value);
    path.value = transport(both.value);
    const active = {
      ...options,
      irq: path.value.kernel ? options.irq : "",
      dpdk: path.value.dpdk ? options.dpdk : "",
    };
    const r: Result = await api("allocate", {
      options: active,
      drafts,
      automatic: auto,
      scope: useSlice.value,
    });
    result.value = r;
    if (!chosen.value) selected.value = r.threads[0]?.role;
  } catch (e) {
    result.value = undefined;
    error.value = String(e);
  } finally {
    pending.value = false;
  }
}
async function show(role = "") {
  automatic.value = false;
  selected.value = role;
  result.value = undefined;
  panel.value?.showModal();
  try {
    Object.assign(options, await api("settings"));
    Object.assign(options.locks, editor.pins("bs"), editor.pins("ue"));
    await plan();
  } catch (e) {
    error.value = String(e);
  }
}
function manual(row: Thread, i: number) {
  if (!row.yaml_path || pending.value) return;
  for (const x of result.value!.threads)
    if (x.yaml_path === row.yaml_path && x.role.split(".")[0] === row.role.split(".")[0])
      options.locks[x.role] = i;
  plan();
}
function lock(row: Thread) {
  for (const x of result.value!.threads)
    if (x.yaml_path === row.yaml_path && x.role.split(".")[0] === row.role.split(".")[0]) {
      if (row.locked) delete options.locks[x.role];
      else options.locks[x.role] = row.target;
    }
  plan();
}
async function apply() {
  const r = result.value;
  if (!r || r.errors.length || pending.value) return;
  try {
    await api("settings", options);
    editor.bind(r.threads);
    panel.value?.close();
  } catch (e) {
    error.value = String(e);
  }
}
function refreshPath() {
  if (panel.value?.open) plan();
}
defineExpose({ show, refreshPath });
</script>
<template>
  <dialog ref="panel" class="allocation">
    <div class="st-caption">
      <strong>{{ t("CPU assignment", "CPU 分配") }}</strong>
      <label><input type="checkbox" v-model="both" :disabled="pending" @change="plan()" /> BS + UE</label>
      <span class="st-space"></span>
      <button v-if="path.network" @click="$emit('network')">
        {{ t("NIC data path", "网卡数据路径") }} ↗
      </button>
      <button @click="plan(true)" :disabled="pending">{{ t("Auto assign", "自动分配") }}</button>
      <button class="current" :disabled="pending || !result || !!result.errors.length" @click="apply">
        {{ t("Use in draft", "写入草稿") }}
      </button>
      <button @click="panel?.close()">{{ t("Close", "关闭") }}</button>
    </div>
    <div class="scope">
      <label
        ><input type="checkbox" v-model="useSlice" :disabled="pending" @change="plan()" />
        {{ t("systemd CPU sets", "systemd 核集合") }}</label
      >
      <span v-if="result">{{
        result.scoped
          ? "rt-workload.slice"
          : useSlice
            ? t("Slice unknown · using Studio affinity", "未读到进程组范围，暂按 Studio 进程判断")
            : t("Inherited from Studio", "继承 Studio 进程")
      }}</span>
      <b v-if="result"
        >{{ t("Available CPUs", "可用核") }}
        {{ formatCpu(result.cores.filter((c) => c.rt != null).map((c) => c.id)) || "—" }}</b
      >
      <button :disabled="pending" @click="plan()">{{ t("Refresh", "刷新") }}</button>
    </div>
    <fieldset :disabled="pending">
      <label v-for="k in (['system', 'dpdk'] as const).filter((x) => x === 'system' || path.dpdk)"
        >{{ k === "system" ? t("System CPUs", "系统预留核") : t("DPDK CPUs", "DPDK 专用核") }}
        <input :aria-label="k" v-model="options[k]" @change="plan()" placeholder="0,2-3"
      /></label>
      <label v-for="s in both ? ['bs', 'ue'] : [editor.state().tab]"
        >{{ s.toUpperCase() }} {{ t("NUMA preference", "绑核就近设备") }}
        <select v-model="options.devices[s]" :aria-label="s + ' NUMA'" @change="plan()">
          <option value="">{{ t("No preference", "无偏好") }}</option>
          <option v-for="d in result?.devices" :value="d.bdf">
            {{ d.ports?.join("/") || d.driver || d.kind }} · {{ d.bdf }} · NUMA {{ d.numa ?? "?" }}
          </option>
        </select></label
      >
    </fieldset>
    <details v-if="path.kernel && result">
      <summary>{{ t("Reserved IRQ CPUs", "IRQ 专用核") }} · {{ options.irq || t("None", "未预留") }}</summary>
      <fieldset :disabled="pending">
        <CpuMap
          irq="reserve"
          :host="{ cpus: result.cores }"
          :zh="zh"
          :fields="['irq']"
          :data="{ irq: options.irq }"
          @edit="
            (_, v) => {
              options.irq = v || '';
              plan();
            }
          "
        />
      </fieldset>
    </details>
    <small>{{
      t(
        "Auto assignment prefers CPUs near the chosen NIC or GPU.",
        "自动分配优先选择与该网卡或 GPU 同一 NUMA 节点的核心。",
      )
    }}</small>
    <p v-if="pending">{{ t("Checking host…", "正在核对主机…") }}</p>
    <p v-if="error || result?.errors.length" class="issues">
      {{
        error ||
        result?.errors
          .map((msg) => (zh ? msg.replace(/CPU (\d+) unavailable/g, "CPU $1 在当前范围内不可用") : msg))
          .join(" · ")
      }}
    </p>
    <template v-if="result">
      <p class="legend">
        {{
          t(
            "Select a thread, then a CPU. Isolation requires systemd or kernel isolation. Deep isolation requires both and SMT isolation. IRQ activity is measured separately.",
            "先选线程，再点核心。隔离核满足 systemd 或内核隔离，深度隔离核同时满足两者及 SMT 隔离。IRQ 单独统计。",
          )
        }}
      </p>
      <div class="core-grid">
        <button
          v-for="c in result.cores"
          :aria-label="'CPU ' + c.id"
          :title="
            'NUMA ' +
            (c.numa ?? '?') +
            ' · SMT ' +
            (c.siblings?.join(', ') || '?') +
            '\n' +
            evidence(c)
              .map(([name, ok, hint]) => name + ' ' + (ok == null ? '?' : ok ? '✓' : '×') + ' ' + hint)
              .join('\n') +
            '\nIRQ · ' +
            irqLabel(c) +
            (c.irq === 'active'
              ? ' · ' + c.irq_count + t(' during sample', ' 次（采样期间）')
              : c.irq === 'idle'
                ? t(' · Assigned, no activity during sample', ' · 已分配，采样期间无中断')
                : '')
          "
          :disabled="pending || c.rt == null || !!result.reserved[c.id] || !chosen?.yaml_path"
          :class="{ current: chosen?.target === c.id }"
          @click="manual(chosen!, c.id)"
        >
          <b>CPU {{ c.id }}</b> · {{ rating(c) }}
          <div v-if="coreTypes[c.id]" :data-kind="coreTypes[c.id]">{{ coreName(c.id, zh) }}</div>
          <div class="checks">
            <span v-for="[name, ok] in evidence(c)" :class="{ pass: ok }"
              >{{ name }} {{ ok == null ? "?" : ok ? "✓" : "×" }}</span
            >
            <span class="irq-state" :class="{ active: c.irq === 'active' }">IRQ {{ irqLabel(c) }}</span>
          </div>
          <small>{{
            result.reserved[c.id]
              ? reservedLabel(result.reserved[c.id])
              : result.threads
                  .filter((x) => x.target === c.id)
                  .map((x) => x.role)
                  .join(" · ") || t("Unassigned", "未分配")
          }}</small>
        </button>
      </div>
      <table>
        <thead>
          <tr>
            <th>{{ t("Thread", "线程") }}</th>
            <th>{{ t("Isolation needed", "隔离需求") }}</th>
            <th>CPU</th>
            <th>{{ t("CPU isolation", "核心等级") }}</th>
            <th>{{ t("Live policy / priority", "运行策略 / 优先级") }}</th>
            <th>{{ t("Lock", "锁定") }}</th>
            <th>{{ t("Constraints", "约束") }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in result.threads" :class="{ picked: r.role === selected }" @click="selected = r.role">
            <td>
              {{ r.role }} <small>{{ r.yaml_path ?? "—" }}</small>
            </td>
            <td>
              <select
                :value="r.need"
                :disabled="pending"
                @change="
                  options.levels[r.role] = Number(($event.target as HTMLSelectElement).value);
                  plan();
                "
              >
                <option v-for="i in [0, 1, 2, 3]" :value="i">{{ isolationName(i, zh) }}</option>
              </select>
            </td>
            <td>
              <select
                :value="r.target"
                :disabled="!r.yaml_path || pending"
                @change="manual(r, Number(($event.target as HTMLSelectElement).value))"
              >
                <option :value="-1">—</option>
                <option
                  v-for="c in result.cores"
                  :value="c.id"
                  :disabled="c.rt == null || !!result.reserved[c.id]"
                >
                  {{ cpuName(c.id, zh) }}
                </option>
              </select>
            </td>
            <td>{{ r.actual == null ? "—" : isolationName(r.actual, zh) }}</td>
            <td>{{ r.running ? r.running.policy + " / " + r.running.priority : "—" }}</td>
            <td>
              <input
                type="checkbox"
                :checked="r.locked"
                :disabled="!r.yaml_path || pending"
                @change="lock(r)"
              />
            </td>
            <td class="issues">{{ issues(r) }}</td>
          </tr>
        </tbody>
      </table>
    </template>
  </dialog>
</template>
<style scoped>
.allocation {
  width: min(1300px, 95vw);
  max-height: 90vh;
  padding: 0 20px 20px;
  border: 1px solid var(--line);
  border-radius: 16px;
  background: var(--paper);
  color: inherit;
}
.allocation::backdrop {
  background: #11182780;
}
.st-caption {
  position: sticky;
  top: 0;
  background: var(--paper);
  padding: 14px 0;
  z-index: 1;
}
fieldset {
  border: none;
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
  padding: 6px 0;
}
fieldset input {
  width: 92px;
}
.scope {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 13px;
  background: var(--surface-alt);
  border-radius: 8px;
  padding: 4px 12px;
  margin-bottom: 8px;
}
.scope b {
  color: var(--primary-strong);
  margin-left: auto;
}
.legend {
  font-size: 13px;
  margin: 10px 0;
}
.checks {
  display: grid;
  grid-template-columns: 1.25fr 1fr;
  gap: 2px;
  text-align: left;
  font-size: 11px;
  margin: 5px 0;
  color: var(--muted-color);
}
.checks .active {
  color: #b45309;
}
.checks .pass {
  color: var(--ok);
  font-weight: 600;
}
.core-grid small {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.core-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(142px, 1fr));
  gap: 5px;
  max-height: 33vh;
  overflow: auto;
}
#studio .core-grid button {
  font-size: 12px;
  padding: 6px 8px;
  min-width: 0;
  border: 1px solid var(--line);
}
small {
  display: block;
  color: var(--muted-color);
}
table {
  width: 100%;
  border-collapse: collapse;
  text-align: left;
  font-size: 13px;
  margin-top: 12px;
}
td,
th {
  border-bottom: 1px solid var(--line);
  padding: 6px;
}
.picked,
tr:hover {
  background: var(--primary-soft);
}
.issues {
  color: var(--warn);
}
</style>
