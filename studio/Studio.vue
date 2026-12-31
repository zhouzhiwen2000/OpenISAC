<script setup lang="ts">
import { editor } from "./editor.js";
import { defineAsyncComponent } from "vue";
import { timing, type ProfileState } from "./profiling";
import { sensingView } from "./sensing";
const Runtime = defineAsyncComponent(() => import("./Runtime.vue"));
import SystemSettings from "./SystemSettings.vue";
import Allocation from "./Allocation.vue";
const monitor = ref<InstanceType<typeof Runtime>>();
const snapshot = ref<ProfileState>({});
const allocation = ref<InstanceType<typeof Allocation>>();
import { ref, computed, onMounted, watchEffect } from "vue";
import {
  owners,
  deviceFields,
  graphState,
  moduleNames,
  moduleLogs,
  describe,
  switches,
  relatedThreads,
  type ModuleId,
  type Binding,
} from "./architecture";
import FlowDiagram from "./FlowDiagram.vue";
import { transport, isolationName, useSlice, coreTypes, cpuName } from "./placement";
const network = ref(false);
import RadioDevices from "./RadioDevices.vue";
const flow = ref<InstanceType<typeof FlowDiagram>>();
const system = ref<InstanceType<typeof SystemSettings>>();
type State = {
  tab: string;
  backend: string;
  template?: string;
  sections: string[];
  plan?: { backend?: string; threads?: Binding[]; error?: string };
};
async function logout() {
  await fetch("/api/logout", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  location.reload();
}
const state = ref<State>(editor.state());
const selected = ref<ModuleId>("radio"),
  resources = ref(false),
  search = ref(""),
  error = ref("");
const zh = ref((localStorage.getItem("studio-language") || navigator.language).startsWith("zh"));
const t = (en: string, cn: string) => (zh.value ? cn : en);
const side = computed(() => state.value.tab);
const bs = computed(() => side.value === "bs");
const planning = computed(() => !["bs", "ue"].includes(side.value));
const threads = computed(
  () => state.value.plan?.threads?.filter((x) => x.role.startsWith(side.value + ".")) || [],
);
const values = ref<Record<string, any>>({});
const names = computed(() => moduleNames(t, bs.value));
const graph = computed(() => graphState(bs.value, state.value.backend, values.value, threads.value, t));
const hardware = computed(() => ["uhd", "omnisdr"].includes(graph.value.radio));
const entry = computed(
  () =>
    hardware.value &&
    !resources.value &&
    !search.value &&
    ["radio_tx", "radio_rx", "sensing_rx"].includes(selected.value),
);
const summary = computed(() => {
  const g = graph.value;
  if (selected.value === "sensing_rx") return g.count + t(" channels", " 路感知");
  const tx = selected.value === "radio_tx";
  const channel = Number(
    editor.radioSource(tx ? "tx_channel" : bs.value ? "uplink.rx_channel" : "rx_channel", "0"),
  );
  return (tx ? "TX" : "RX") + (channel + (g.radio === "omnisdr" ? 1 : 0));
});
const navigation = computed<{ label: string; items: ModuleId[] }[]>(() => {
  const tx: ModuleId[] = ["udp_input", "ldpc_encode", "ofdm_mod", "radio_tx"];
  const rx: ModuleId[] = [
    "radio_rx",
    ...(!bs.value ? ["sync" as const] : []),
    "ofdm_demod",
    "ldpc_decode",
    "udp_output",
  ];
  return [
    { label: t("Downlink", "下行"), items: bs.value ? tx : rx },
    { label: t("Uplink", "上行"), items: bs.value ? rx : tx },
    {
      label: t("Timing & sensing", "时差与感知"),
      items: bs.value
        ? ["ertm", "sensing_rx", "sensing", "rd", "recording"]
        : ["ertm", "reference", "sensing", "rd"],
    },
    {
      label: t("Shared", "公共配置"),
      items: ["radio", "frame", "uplink", "arq", "zmq", "measurement", "sim", "main"],
    },
  ];
});
const shared = computed(() => navigation.value[3].items);
function update() {
  state.value = editor.state();
  network.value = transport().network;
  if (!planning.value) values.value = Object.fromEntries(switches.map((k) => [k, editor.value(k)]));
}
const visible = ref(0);
const cpus = ref<number[]>([]);
const logs = computed(() =>
  moduleLogs(selected.value, state.value.backend, bs.value, editor.logs(), graph.value.radio),
);
function pin(row: Binding, event: Event) {
  const target = Number((event.target as HTMLSelectElement).value);
  editor.bind(
    threads.value.map((b) => ({ ...b, target: b.yaml_path === row.yaml_path ? target : b.core })),
    true,
  );
}
function bindings(id: ModuleId) {
  if (diagram.value.muted[id]) return [];
  return relatedThreads(id, threads.value, bs.value, state.value.backend);
}
const profileBlock = computed(
  () =>
    !search.value &&
    (navigation.value.slice(0, 3).some((group) => group.items.includes(selected.value)) ||
      (bs.value && selected.value === "measurement")),
);
const enabled = computed(() => snapshot.value.profiling?.[side.value] || []);
const active = computed(() => {
  const p = snapshot.value.programs?.[side.value];
  return p?.code === null && p.backend === state.value.backend ? p : undefined;
});
const live = computed(() => active.value?.sensing);
const view = computed(() => sensingView(live.value, t, !!active.value));
const current = computed(() => view.value.lines[selected.value]);
const diagram = computed(() => {
  const status = live.value;
  if (!status) return graph.value;
  const v = { ...values.value };
  v["sensing.rx_channel_count"] = status.channels;
  v["sensing.bi_enabled"] = status.channels > 0;
  v["sensing.backend_processing_enabled"] = status.rd?.backend ?? false;
  const recording = status.iq.some((ch) => ch && ch.state !== "off");
  v["iq_recording.enabled"] = recording;
  for (const key of switches) {
    if (key.startsWith("iq_recording.") && key !== "iq_recording.enabled")
      v[key] = view.value.taps.has(key.slice("iq_recording.".length));
  }
  const result = graphState(bs.value, state.value.backend, v, threads.value, t);
  if (status.channels) {
    if (!result.rd) result.muted.rd = view.value.lines.rd?.label;
    if (recording) delete result.muted.recording;
    else result.muted.recording = view.value.lines.recording?.label;
  }
  return result;
});
function profileLine(id: ModuleId) {
  if (!enabled.value.includes(id) || diagram.value.muted[id] || !active.value) return "";
  if (!active.value.profile_ready) return t("Probe unavailable", "探针未连接");
  const m = active.value.metrics?.[id];
  return m ? timing(m, t) : t("Sampling…", "采样中…");
}
function profileDetail(id: ModuleId) {
  const m = active.value?.metrics?.[id];
  if (!m?.calls || !profileLine(id)) return "";
  return (
    t("Host time per call, including waits and nested work", "主机侧单次平均耗时，含等待和内部调用") +
    " · " +
    t("Samples", "计时样本") +
    " " +
    m.samples +
    "/" +
    m.calls +
    (state.value.backend === "cpu"
      ? ""
      : t(" · Excludes asynchronous GPU completion", " · 不等待异步 GPU 完成"))
  );
}
function subtitle(id: ModuleId) {
  const g = diagram.value,
    v = values.value;
  const line = view.value.lines[id];
  if (line) return line.label;
  if (g.muted[id]) return g.muted[id]!;
  const cores = [
    ...new Set(
      bindings(id)
        .map((b) => b.core)
        .filter((i) => i >= 0),
    ),
  ];
  const cpu = cores.length
    ? "CPU " + cores.slice(0, 3).join(",") + (cores.length > 3 ? "…" : "")
    : t("Unbound", "未绑核");
  const addr = (dir: string) => "UDP · " + (v["udp_" + dir + "_port"] || "—");
  switch (id) {
    case "udp_input":
      return addr("input");
    case "udp_output":
      return addr("output");
    case "radio_rx":
    case "radio_tx":
      return g.radio.toUpperCase() + " · " + cpu;
    case "sensing_rx":
      return (v["sensing.joint_rx"] ? "Joint RX · " : "") + g.count + " CH";
    case "ertm":
      return bs.value ? (v["uplink.ertm_report_interval_frames"] || 32) + t(" frames", " 帧 / 次") : "TO_UE";
    case "sensing":
      return bs.value
        ? "CSI"
        : g.absolute
          ? t("eRTM correction", "eRTM 校正")
          : t("LoS tracking", "直达径跟踪");
    case "recording":
      return t("Capture", "采集");
    case "rd":
      return "RD / CFAR";
    case "reference":
      return t("Remodulate", "重调制");
    case "measurement":
      return "PRBS";
    default:
      return cpu;
  }
}
function select(id: ModuleId) {
  selected.value = id;
  search.value = "";
  resources.value = false;
  document.querySelector<HTMLElement>(".config-scroll")?.scrollTo(0, 0);
}
const prerequisites = computed<ModuleId[]>(() => {
  const id = selected.value,
    g = diagram.value;
  const links: ModuleId[] = [];
  if (
    !g.ul &&
    (id === "ertm" ||
      id === "arq" ||
      (bs.value
        ? ["radio_rx", "ofdm_demod", "ldpc_decode", "udp_output"]
        : ["udp_input", "ldpc_encode", "ofdm_mod", "radio_tx"]
      ).includes(id))
  )
    links.push("uplink");
  if (!g.sensing && ["rd", "sensing", "reference", "recording"].includes(id))
    links.push(bs.value ? "sensing_rx" : "sensing");
  if (["radio_tx", "radio_rx", "sim", "sensing_rx"].includes(id))
    links.push(g.sim && id !== "sim" ? "sim" : "radio");
  if (id === "reference") links.push("frame");
  if (["ofdm_demod", "ofdm_mod"].includes(id)) links.push("frame");
  if (["ldpc_decode", "ldpc_encode"].includes(id)) links.push("arq");
  if (id === "ertm" || id === "sensing" || id === "ofdm_demod") links.push("zmq");
  if (bs.value && g.prbs && (id === "udp_input" || id === "ertm")) links.push("measurement");
  return links.filter((x) => x !== id);
});
async function run(fn: () => Promise<void>) {
  try {
    error.value = "";
    await fn();
    update();
  } catch (e) {
    error.value = String(e);
  }
}
function switchTo(tab: string) {
  flow.value?.reset();
  select("radio");
  resources.value = false;
  run(() => editor.switch(tab));
}
function toggleTheme() {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try {
    localStorage.setItem("oisac.theme", root.dataset.theme);
  } catch {}
}
const labels: Record<string, string> = {
  "Radio backend": "射频后端",
  "Channel simulator": "信道仿真",
  "RF / Sampling": "射频与采样",
  "Radio Device Args": "设备参数",
  "Radio Device / Link": "设备与链路",
  "Clock / Time Sources": "参考时钟与时间源",
  "OFDM Frame": "OFDM 帧结构",
  Downlink: "下行",
  Uplink: "上行",
  Sensing: "感知",
  "IQ Recording": "IQ 记录",
  "Payload modulation": "载荷调制",
  "Resource Preview": "时频资源预览",
  "Measurement mode": "测量模式",
  Network: "网络",
  "CPU Cores": "CPU 绑核",
  Logging: "日志",
  "Sync / Tracking": "同步与跟踪",
  "Runtime / Debug": "运行与调试",
};
watchEffect(() => {
  document.body.dataset.workloadSlice = String(useSlice.value);
  const tab = state.value.tab;
  const lang = zh.value;
  document.documentElement.lang = lang ? "zh-CN" : "en";
  localStorage.setItem("studio-language", lang ? "zh" : "en");
  document.body.classList.toggle("mapping", planning.value);
  if (tab === "bs" || tab === "ue") {
    const id = selected.value;
    const backend = state.value.backend;
    document.body.classList.toggle("resource-mode", resources.value);
    visible.value = editor.filter(
      (section: string, key: string) =>
        id === "all" ||
        (!(hardware.value && deviceFields.has(key)) &&
          (section !== "CUDA" || backend !== "cpu") &&
          owners(section, key, bs.value).includes(id)),
      lang
        ? { ...labels, Network: id === "zmq" ? "ZMQ 与控制" : id === "all" ? "网络" : "UDP 载荷" }
        : { Network: id === "zmq" ? "ZMQ & control" : id === "all" ? "Network" : "UDP payload" },
      search.value,
    );
    for (const [id, en, cn] of [
      ["saveBtn", "Save YAML", "保存 YAML"],
      ["reloadBtn", "Reload", "重新加载"],
    ])
      document.getElementById(id)!.textContent = t(en, cn);
  }
});
onMounted(() => {
  fetch("/api/hardware")
    .then((r) => r.json())
    .then((h) => {
      const online = (h.cpus || []).filter((c: any) => c.online);
      cpus.value = online.map((c: any) => c.id);
      coreTypes.value = Object.fromEntries(online.map((c: any) => [c.id, c.core_class]));
    })
    .catch(() => {});
  window.addEventListener("studio-update", update);
  update();
});
</script>
<template>
  <Allocation ref="allocation" :zh="zh" @network="system?.show('network')" />
  <header class="st-top">
    <strong>OpenISAC <em>Studio</em></strong>
    <button class="current" @click="switchTo(bs ? 'bs' : 'ue')">{{ t("Architecture", "程序架构") }}</button>
    <button @click="editor.showHardware()">{{ t("Hardware", "硬件资源") }}</button>
    <button v-if="!planning" @click="allocation?.show()">{{ t("Tuning", "性能调优") }}</button>
    <SystemSettings
      @tune="allocation?.show()"
      @network-change="allocation?.refreshPath()"
      ref="system"
      :zh="zh"
    /><Runtime ref="monitor" @snapshot="snapshot = $event" :zh="zh" :active="side" :engine="state.backend" />
    <button v-if="editor.authenticated" @click="logout">{{ t("Sign out", "退出登录") }}</button>
    <div class="st-space"></div>
    <button @click="zh = !zh">{{ zh ? "EN" : "中文" }}</button>
    <button @click="toggleTheme">◐ {{ t("Theme", "主题") }}</button>
  </header>
  <div class="st-tools" :data-plan-backend="state.plan?.backend">
    <button v-for="v in ['bs', 'ue']" :class="{ current: side === v }" @click="switchTo(v)">
      {{ v.toUpperCase() }}
    </button>
    <div id="st-run" v-show="!planning" />
    <template v-if="!planning">
      <select
        aria-label="Backend"
        :value="state.backend"
        @change="editor.backend(($event.target as HTMLSelectElement).value)"
      >
        <option v-for="v in ['cpu', 'cuda']" :value="v">{{ v.toUpperCase() }}</option>
      </select>

      <select
        aria-label="Template"
        :value="state.template || ''"
        @change="run(() => editor.load(($event.target as HTMLSelectElement).value))"
      >
        <option value="">{{ side.toUpperCase() }}.yaml</option>
        <option v-for="v in editor.templates.filter((x: string) => x.startsWith(side.toUpperCase() + '_'))">
          {{ v }}
        </option>
      </select>
    </template>
    <button
      v-for="(v, i) in ['planner', 'sensingPlanner']"
      :class="{ current: side === v }"
      @click="switchTo(v)"
    >
      {{ i ? t("Sensing map", "感知资源图") : t("Resource map", "通信资源图") }}
    </button>
    <div class="st-space"></div>
    <input
      v-if="!planning"
      v-model="search"
      type="search"
      :placeholder="t('Search YAML keys…', '搜索 YAML 键名…')"
      @input="resources = false"
    />
  </div>
  <div v-if="error || state.plan?.error" class="st-error">{{ error || state.plan?.error }}</div>
  <main v-if="!planning" class="st-work">
    <nav>
      <button :class="{ current: selected === 'all' }" @click="select('all')">{{ names.all }}</button>
      <template v-for="group in navigation" :key="group.label">
        <div class="st-group">{{ group.label }}</div>
        <button
          v-for="id in group.items"
          :key="id"
          :data-module="id"
          :class="{ current: selected === id, muted: diagram.muted[id] }"
          @click="select(id)"
        >
          {{ names[id] }}
        </button>
      </template>
    </nav>
    <div class="st-graph">
      <div class="st-caption">
        <strong
          >{{ side.toUpperCase() }} · {{ state.backend.toUpperCase() }} ·
          {{ graph.radio.toUpperCase() }}</strong
        >
        <div class="st-space"></div>
        <button @click="flow?.zoom(0.85)">−</button>
        <button @click="flow?.reset()">{{ Math.round((flow?.scale || 1) * 100) }}%</button>
        <button @click="flow?.zoom(1.15)">+</button>
      </div>
      <FlowDiagram
        ref="flow"
        :bs="bs"
        :graph="diagram"
        :selected="selected"
        :names="names"
        :subtitle="subtitle"
        :profile-line="profileLine"
        :profile-detail="profileDetail"
        :enabled="enabled"
        :t="t"
        :dd-tx="live ? view.taps.has('dd_tx') : !!values['iq_recording.dd_tx']"
        @select="select"
      />
      <div class="st-legend">
        <span>{{ t("Data", "数据") }}</span
        ><span>{{ t("Reference", "参考") }}</span
        ><span>{{ t("Timing / eRTM", "时序 / eRTM") }}</span
        ><span>{{ t("Disabled", "未启用") }}</span>
      </div>
      <div class="st-shared">
        <button
          v-for="id in shared"
          :key="id"
          :data-module="id"
          :class="{ current: selected === id, muted: diagram.muted[id] }"
          @click="select(id)"
        >
          {{ names[id] }}
        </button>
      </div>
      <div class="st-detail">
        <span v-if="graph.simUlMissing || graph.simSenseMissing"
          >{{ t("SIM routing off", "SIM 采样路径未开启") }} · {{ graph.simUlMissing ? "enable_uplink " : ""
          }}{{ graph.simSenseMissing ? "enable_sensing_rx" : ""
          }}<button @click="select('sim')">↗ {{ names.sim }}</button><br
        /></span>
        <strong>{{ names[selected] }}</strong>
        <label v-if="profileBlock" class="profile-option">
          <input
            type="checkbox"
            :checked="enabled.includes(selected)"
            :disabled="
              !monitor ||
              monitor.pending ||
              !snapshot.profiling ||
              (!!diagram.muted[selected] && !enabled.includes(selected))
            "
            @change="monitor?.profile(selected, ($event.target as HTMLInputElement).checked)"
          />
          {{ t("Profile", "性能分析") }}
        </label>
        <small v-if="profileDetail(selected)" class="profile-detail" :title="profileDetail(selected)">
          {{ t("Host avg", "主机侧平均耗时") }} {{ profileLine(selected) }} · {{ t("Samples", "样本") }}
          {{ active?.metrics?.[selected]?.samples }}/{{ active?.metrics?.[selected]?.calls }}
        </small>
        <div v-if="current" class="st-live">{{ t("Now", "当前") }} · {{ current.detail }}</div>
        <template v-else>
          <span v-if="diagram.muted[selected]">{{ diagram.muted[selected] }}</span>
          {{ describe(selected, bs, t) }}
        </template>
        <button v-for="id in prerequisites" @click="select(id)">↗ {{ names[id] }}</button>
        <button
          v-if="['radio_rx', 'radio_tx', 'sensing_rx'].includes(selected) && network"
          @click="system?.show('network')"
        >
          ↗ {{ t("NIC data path", "网卡数据路径") }}
        </button>
      </div>
    </div>
    <div class="st-properties">
      <strong>{{ search ? t("Search", "搜索") : names[selected] }}</strong>
      <button
        :class="{ current: !resources }"
        :title="
          t(
            'Save to YAML for the next launch. Live changes stay in the running program.',
            '保存到 YAML，下次启动时生效。运行中的调整不会写回 YAML。',
          )
        "
        @click="resources = false"
      >
        {{ t("Startup defaults", "启动默认值") }}
      </button>
      <button
        :class="{ current: resources }"
        @click="
          resources = true;
          search = '';
        "
      >
        {{ t("CPU & logs", "绑核与日志") }}
      </button>
    </div>
    <RadioDevices
      v-if="entry"
      :key="side + graph.radio + selected"
      :bs="bs"
      :backend="graph.radio"
      :zh="zh"
      :path="selected"
      :summary="summary"
      :inactive="!values['uplink.enabled'] && selected === (bs ? 'radio_rx' : 'radio_tx')"
    />
    <div v-if="resources" class="st-thread-panel">
      <div class="st-group">{{ t("Threads in this module", "模块关联线程") }}</div>
      <p v-if="!bindings(selected).length">
        {{ diagram.muted[selected] || t("No separately assignable thread.", "此模块没有可单独分配的线程。") }}
      </p>
      <div class="module-binding" v-for="b in bindings(selected)" :key="b.role">
        <button @click="allocation?.show(b.role)">
          <strong>{{ b.role }}</strong>
          <small
            >{{ b.channels.length ? "CH " + b.channels.join(",") + " · " : ""
            }}{{ b.core < 0 ? t("Unbound", "未绑核") : cpuName(b.core, zh) }} · {{ t("Needs", "需求") }}
            {{ isolationName(b.required_rt, zh) }}</small
          >
          <code>{{ b.yaml_path || t("Managed by backend", "后端管理") }}</code>
        </button>
        <select v-if="b.yaml_path" :aria-label="b.role" :value="b.core" @change="pin(b, $event)">
          <option :value="-1">{{ t("Unbound", "未绑核") }}</option>
          <option v-for="i in cpus.includes(b.core) || b.core < 0 ? cpus : [b.core, ...cpus]" :value="i">
            {{ cpuName(i, zh) }}
          </option>
        </select>
      </div>
      <button class="current" @click="allocation?.show()">{{ t("CPU assignment", "CPU 分配") }}</button>
      <template v-if="logs.length">
        <div class="st-group">{{ t("Log levels · inherit from parent", "日志级别 · inherit 跟随上级") }}</div>
        <label class="module-binding" v-for="m in logs" :key="m.path"
          ><code>{{ m.path }}</code>
          <select
            :aria-label="'log ' + m.path"
            :value="m.level"
            @change="editor.logLevel(m.path, ($event.target as HTMLSelectElement).value)"
          >
            <option v-for="level in m.options">{{ level }}</option>
          </select>
        </label></template
      >
    </div>
    <div v-else-if="search && !visible" class="st-thread-panel">
      {{ t("No matching fields", "没有匹配的参数") }}
    </div>
    <div v-else-if="!visible && !search && !entry" class="st-thread-panel">
      <p>
        {{
          diagram.muted[selected] ||
          t("No independent settings for this configuration.", "当前配置下没有独立参数。")
        }}
      </p>
      <button v-for="id in prerequisites" class="current" @click="select(id)">↗ {{ names[id] }}</button>
    </div>
  </main>
</template>
