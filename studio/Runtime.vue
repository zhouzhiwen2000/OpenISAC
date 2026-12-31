<script setup lang="ts">
import { editor } from "./editor.js";
import { useSlice as scope, cpuName } from "./placement";
import type { ProfileState } from "./profiling";
import { ref, watch, nextTick, computed, onMounted, onUnmounted } from "vue";
import { init, use, type ECharts } from "echarts/core";
import { LineChart } from "echarts/charts";
import { GridComponent, TooltipComponent, LegendComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
use([LineChart, GridComponent, TooltipComponent, LegendComponent, CanvasRenderer]);
const props = defineProps<{ zh: boolean; active: string; engine: string }>();
const t = (en: string, cn: string) => (props.zh ? cn : en);
const dialog = ref<HTMLDialogElement>(),
  chartNode = ref<HTMLElement>();
const side = ref("bs"),
  backend = ref("cpu"),
  uhd = ref(true),
  samples = ref(30),
  msg = ref(""),
  pending = ref(false);
const status = ref<any>({}),
  report = ref<any>();
const emit = defineEmits<{ snapshot: [data: ProfileState] }>();
watch(status, (value) => emit("snapshot", value));
const proc = computed(() => status.value.programs?.[side.value]);
const point = computed(() => status.value.point);
const running = computed(() => proc.value && proc.value.code == null);
const activeProc = computed(() => status.value.programs?.[props.active]);
const activeRunning = computed(() => activeProc.value?.pid && activeProc.value.code == null);
const available = computed(() => status.value.available?.[props.active]?.includes(props.engine));
const note = ref("");
let generation = 0,
  timer: number;
async function refresh() {
  const token = ++generation;
  try {
    const r = await fetch("/api/runtime?brief=1");
    if (r.status === 401) {
      location.reload();
      return;
    }
    if (!r.ok) throw Error(r.statusText);
    const data = await r.json();
    if (token === generation && !dialog.value?.open) status.value = data;
  } catch {
    if (token === generation && !dialog.value?.open) status.value = {};
  }
}
function poll() {
  if (!pending.value && !dialog.value?.open && !document.hidden) void refresh();
}
onMounted(() => {
  poll();
  function tick() {
    poll();
    const live = ["bs", "ue"].some((s) => status.value.programs?.[s]?.code === null);
    timer = window.setTimeout(tick, live ? 1000 : 2500);
  }
  timer = window.setTimeout(tick, 1000);
  document.addEventListener("visibilitychange", poll);
});
onUnmounted(() => {
  clearTimeout(timer);
  document.removeEventListener("visibilitychange", poll);
  ws?.close();
  chart?.dispose();
});
function quick(action: string) {
  const name = props.active.toUpperCase();
  if (
    action === "start" &&
    !window.confirm(
      t(
        "Start " + name + " (" + props.engine.toUpperCase() + ") using saved " + name + ".yaml?",
        "使用已保存的 " + name + ".yaml 启动 " + name + "（" + props.engine.toUpperCase() + "）？",
      ),
    )
  )
    return;
  void act(action, true);
}
let ws: WebSocket | undefined, chart: ECharts | undefined;
const trend: any[] = [];
function append(p: any) {
  if (!p || trend.at(-1)?.time === p.time) return;
  const load = p.cores.map((c: any) => c.load).filter((x: any) => x != null);
  const irq = p.cores.map((c: any) => c.irq).filter((x: any) => x != null);
  const sum = (x: number[]) => x.reduce((a, b) => a + b, 0);
  trend.push({
    time: new Date(p.time * 1000).toLocaleTimeString(),
    cpu: load.length ? sum(load) / load.length : null,
    irq: irq.length ? sum(irq) : null,
  });
  if (trend.length > 300) trend.shift();
}
function draw() {
  chart?.setOption({
    animation: false,
    tooltip: { trigger: "axis" },
    legend: { textStyle: { color: "#8795b0" } },
    grid: { left: 55, right: 80, bottom: 25, top: 36 },
    xAxis: { type: "category", data: trend.map((x) => x.time) },
    yAxis: [
      { type: "value", min: 0, max: 100 },
      { type: "value", splitLine: { show: false } },
    ],
    series: [
      { type: "line", name: "CPU %", showSymbol: false, data: trend.map((x) => x.cpu) },
      { type: "line", name: "IRQ/s", showSymbol: false, yAxisIndex: 1, data: trend.map((x) => x.irq) },
    ],
  });
}
async function show() {
  side.value = editor.state().tab === "ue" ? "ue" : "bs";
  backend.value = editor.state().backend;
  dialog.value?.showModal();
  await nextTick();
  chart = init(chartNode.value!);
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/runtime");
  ws.onmessage = (e) => {
    const data = JSON.parse(e.data);
    if (data.history) {
      trend.length = 0;
      data.history.forEach(append);
    } else {
      status.value = data;
      append(data.point);
    }
    draw();
  };
  ws.onclose = (e) => {
    if (e.code === 1008) location.reload();
    else if (dialog.value?.open) msg.value = t("Disconnected", "连接断开");
  };
}
function close() {
  ws?.close();
  poll();
  chart?.dispose();
  chart = undefined;
}
async function profile(module: string, enabled: boolean) {
  if (pending.value) return;
  pending.value = true;
  generation++;
  note.value = "";
  try {
    const r = await fetch("/api/runtime", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "profile", side: props.active, module, enabled }),
    });
    const data = await r.json();
    if (!r.ok) throw Error(data.error || r.statusText);
    status.value = data;
  } catch (e) {
    note.value = String(e);
    await refresh();
  } finally {
    pending.value = false;
  }
}
defineExpose({ profile, pending });
async function act(action: string, quickAction = false) {
  generation++;
  note.value = "";
  pending.value = true;
  msg.value = "";
  try {
    const r = await fetch("/api/runtime", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action,
        side: quickAction ? props.active : side.value,
        backend: quickAction ? props.engine : backend.value,
        uhd: uhd.value ? "auto" : false,
        scope: scope.value,
        samples: samples.value,
      }),
    });
    const data = await r.json();
    if (!r.ok) throw Error(data.error || r.statusText);
    if (data.baseline) report.value = data;
    status.value = await (await fetch("/api/runtime")).json();
  } catch (e) {
    msg.value = String(e);
    if (quickAction) note.value = msg.value;
  } finally {
    pending.value = false;
  }
}
const events = computed(() =>
  Object.entries(point.value?.events || {})
    .map(([k, v]) => k + " " + v)
    .join(" · "),
);
</script>
<template>
  <Teleport to="#st-run">
    <div class="quick">
      <button
        class="start"
        :disabled="pending || activeRunning || !available"
        @click="quick('start')"
        :title="t('Start from saved YAML', '按已保存 YAML 启动')"
      >
        <svg viewBox="0 0 12 12"><path d="M2 1L11 6L2 11Z" /></svg>{{ t("Start", "启动") }}
      </button>
      <button
        class="stop"
        :disabled="pending || !activeRunning || activeProc?.managed === false"
        @click="quick('stop')"
      >
        <svg viewBox="0 0 12 12"><rect x="1" y="1" width="10" height="10" rx="1" /></svg
        >{{ t("Stop", "停止") }}
      </button>
      <small role="status" v-if="activeRunning"
        >{{ activeProc.managed === false ? t("External · ", "外部启动 · ") : ""
        }}{{ activeProc.backend?.toUpperCase() }} · PID {{ activeProc.pid }}</small
      >
      <small v-else-if="activeProc?.code != null">{{ t("Exit", "退出码") }} {{ activeProc.code }}</small>
      <small v-else-if="available === false">{{ t("Unavailable", "后端不可用") }}</small>
      <button v-if="note" class="st-error" @click="note = ''">{{ note }} ×</button>
    </div>
  </Teleport>
  <button @click="show">{{ t("Runtime", "运行监控") }}</button>
  <dialog class="monitor" ref="dialog" @close="close">
    <div class="st-caption">
      <button v-for="s in ['bs', 'ue']" :class="{ current: s === side }" @click="side = s">
        {{ s.toUpperCase() }}
      </button>
      <select
        :value="running ? proc.backend : backend"
        :disabled="running"
        @change="backend = ($event.target as HTMLSelectElement).value"
      >
        <option
          v-for="v in ['cpu', 'cuda']"
          :value="v"
          :disabled="!status.available?.[side]?.includes(v)"
        >
          {{ v.toUpperCase() }}
        </option>
      </select>
      <label v-if="proc?.managed !== false" title="studio-uhd.conf"
        ><input
          type="checkbox"
          :checked="running ? proc.uhd : uhd"
          :disabled="running"
          @change="uhd = ($event.target as HTMLInputElement).checked"
        />
        {{ t("Studio UHD settings", "Studio 网卡配置") }}</label
      >
      <label v-if="proc?.managed !== false" title="rt-workload.slice"
        ><input
          type="checkbox"
          :checked="running ? proc.scope : scope"
          :disabled="running"
          @change="scope = ($event.target as HTMLInputElement).checked"
        />
        {{ t("systemd CPU sets", "systemd 核集合") }}</label
      >
      <button
        class="current"
        :disabled="pending || running || !status.available?.[side]?.includes(backend)"
        @click="act('start')"
      >
        {{ t("Start from saved YAML", "按已保存 YAML 启动") }}
      </button>
      <button :disabled="pending || !running || proc?.managed === false" @click="act('stop')">
        {{ t("Stop", "停止") }}
      </button>
      <span v-if="proc?.managed === false">{{ t("External", "外部启动") }} · PID {{ proc.pid }}</span>
      <span v-else>{{ running ? "PID " + proc.pid : proc ? "Exit " + proc.code : "—" }}</span>
      <div class="st-space"></div>
      <button @click="dialog?.close()">{{ t("Close", "关闭") }}</button>
    </div>
    <p v-if="uhd && !status.uhd_config && !running">
      {{
        t(
          "Using system UHD settings until studio-uhd.conf is saved.",
          "尚未保存 studio-uhd.conf，启动时使用系统 UHD 配置。",
        )
      }}
    </p>
    <p v-if="msg">{{ msg }}</p>
    <div ref="chartNode" class="trend"></div>
    <div class="rt-cores">
      <span v-for="c in point?.cores"
        ><strong>{{ cpuName(c.id, zh) }}</strong> {{ c.load ?? "?" }}%<br />{{ c.mhz ?? "?" }} MHz ·
        {{ c.irq ?? "?" }} IRQ/s</span
      >
    </div>
    <table>
      <thead>
        <tr>
          <th>TID</th>
          <th>{{ t("Thread", "线程") }}</th>
          <th>{{ t("Plan", "计划") }}</th>
          <th>{{ t("Allowed", "允许") }}</th>
          <th>{{ t("Last CPU", "最近运行核") }}</th>
          <th>{{ t("Policy / RT priority", "策略 / 实时优先级") }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="p in proc?.threads" :class="{ mismatch: p.matches === false }">
          <td>{{ p.tid }}</td>
          <td>{{ p.role || p.name }}</td>
          <td>{{ p.planned ?? "—" }}</td>
          <td>{{ p.allowed?.join(",") ?? "?" }}</td>
          <td>{{ p.cpu }}</td>
          <td>{{ p.policy }} / {{ p.priority }}</td>
        </tr>
      </tbody>
    </table>
    <details>
      <summary>{{ t("Network rates", "网络速率") }}</summary>
      <table>
        <thead>
          <tr>
            <th>NIC</th>
            <th>RX B/s</th>
            <th>TX B/s</th>
            <th>RX / TX drops/s</th>
            <th>RX / TX errors/s</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(n, k) in point?.net as Record<string, any>">
            <td>{{ k }}</td>
            <td>{{ n.rx_bytes ?? "?" }}</td>
            <td>{{ n.tx_bytes ?? "?" }}</td>
            <td>{{ n.rx_dropped ?? "?" }} / {{ n.tx_dropped ?? "?" }}</td>
            <td>{{ n.rx_errors ?? "?" }} / {{ n.tx_errors ?? "?" }}</td>
          </tr>
        </tbody>
      </table>
    </details>
    <p>{{ events }}</p>
    <pre>{{ proc?.logs.slice(-18).join("\n") }}</pre>
    <div class="st-caption">
      <input type="number" min="2" max="300" v-model.number="samples" /> s
      <button @click="act('baseline')">{{ t("Save baseline", "保存基线") }}</button
      ><button @click="act('compare')">{{ t("Compare", "对比") }}</button>
    </div>
    <template v-if="report">
      <p>{{ t("Baseline", "基线") }} · {{ report.baseline.samples }} s</p>
      <table v-if="report.current">
        <thead>
          <tr>
            <th>CPU</th>
            <th>CPU %</th>
            <th>IRQ/s</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(v, i) in report.baseline.cores as Record<string, any>">
            <td>{{ i }}</td>
            <td>{{ v.load ?? "?" }} → {{ report.current.cores[i]?.load ?? "?" }}</td>
            <td>{{ v.irq ?? "?" }} → {{ report.current.cores[i]?.irq ?? "?" }}</td>
          </tr>
        </tbody>
      </table>
      <pre>{{ JSON.stringify([report.baseline.net, report.current?.net], null, 2) }}</pre>
    </template>
  </dialog>
</template>
<style scoped>
.quick,
.quick button {
  display: flex;
  align-items: center;
  gap: 6px;
  white-space: nowrap;
}
#studio .quick .start {
  background: #08795e;
  color: white;
}
#studio .quick .stop {
  background: #ba3541;
  color: white;
}
#studio .quick button:enabled:hover {
  filter: brightness(1.15);
}
.quick svg {
  width: 12px;
  height: 12px;
  fill: currentColor;
}
.quick small {
  color: var(--muted-color);
  font-size: 12px;
}

.monitor {
  width: min(1360px, 94vw);
  max-height: 90vh;
  background: var(--paper);
  color: var(--text-color);
  border: 1px solid var(--line);
  border-radius: 12px;
}
.monitor::backdrop {
  background: #11182780;
}
.st-caption {
  position: sticky;
  top: -16px;
  background: var(--paper);
  z-index: 2;
  padding: 10px;
  flex-wrap: wrap;
}
.trend {
  height: 216px;
  width: 100%;
}
.rt-cores {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
  gap: 6px;
  max-height: 200px;
  overflow: auto;
}
.rt-cores span,
pre {
  padding: 8px;
  background: var(--surface-alt);
  font-size: 12px;
}
pre {
  max-height: 230px;
  overflow: auto;
}
table {
  font-size: 12px;
  width: 100%;
  text-align: left;
  overflow-wrap: anywhere;
  margin: 12px 0;
}
td,
th {
  border-bottom: 1px solid var(--line);
  padding: 5px;
}
.mismatch,
p {
  color: var(--warn);
}
</style>
