<script setup lang="ts">
import { computed, ref, watch } from "vue";
import type { ModuleId, GraphState, Translate } from "./architecture";
const props = defineProps<{
  bs: boolean;
  graph: GraphState;
  selected: ModuleId;
  names: Record<ModuleId, string>;
  subtitle: (id: ModuleId) => string;
  profileLine: (id: ModuleId) => string;
  profileDetail: (id: ModuleId) => string;
  enabled: ModuleId[];
  t: Translate;
  ddTx: boolean;
}>();
const emit = defineEmits<{ select: [id: ModuleId] }>();
const scale = ref(1),
  dx = ref(0),
  dy = ref(0);
let drag: { x: number; y: number } | null = null;
function pan(e: PointerEvent) {
  if (!drag) return;
  const factor = 1 / ((e.currentTarget as SVGSVGElement).getScreenCTM()?.a || 1);
  dx.value += (e.clientX - drag.x) * factor;
  dy.value += (e.clientY - drag.y) * factor;
  drag = { x: e.clientX, y: e.clientY };
}
function zoom(n: number) {
  scale.value = Math.max(0.6, Math.min(2.6, scale.value * n));
}
function reset() {
  scale.value = 1;
  dx.value = dy.value = 0;
}
watch(() => props.bs, reset);
defineExpose({ zoom, reset, scale });
type Node = { id: ModuleId; x: number; y: number; w: number };
type Edge = {
  from: ModuleId;
  to: ModuleId;
  d: string;
  kind: "data" | "timing" | "reference";
  label?: string;
  x?: number;
  y?: number;
  off?: boolean;
};
const plot = computed(() => {
  const { bs, t, graph } = props;
  const nodes: Node[] = [],
    edges: Edge[] = [];
  const lanes: { y: number; name: string; off: boolean; status: string }[] = [];
  function node(id: ModuleId, x: number, y: number, w = bs ? 202 : 174) {
    const item = { id, x, y, w };
    nodes.push(item);
    return item;
  }
  function chain(ids: ModuleId[], xs: number[], y: number) {
    let prev: Node | undefined;
    ids.forEach((id, i) => {
      const curr = node(id, xs[i], y, !bs && id === "sensing" ? 190 : undefined);
      if (prev)
        edges.push({
          from: prev.id,
          to: id,
          kind: prev.id === "reference" ? "reference" : "data",
          d: "M" + (prev.x + prev.w / 2) + " " + y + " H" + (curr.x - curr.w / 2 - 3),
        });
      prev = curr;
    });
  }
  const ul = t("Uplink", "上行"),
    dl = t("Downlink", "下行");
  const status = (on: boolean) => (on ? t("Enabled", "已启用") : t("Disabled", "未启用"));
  lanes.push(
    {
      name: bs ? ul + t(" · receive", " · 接收") : dl + t(" · receive", " · 接收"),
      y: 78,
      off: bs && !graph.ul,
      status: bs ? status(graph.ul) : "",
    },
    {
      name: bs ? dl + t(" · transmit", " · 发射") : t("Bistatic sensing", "双站感知"),
      y: 298,
      off: !bs && !graph.sensing,
      status: bs ? "" : status(graph.sensing),
    },
    {
      name: bs ? t("Monostatic sensing", "单站感知") : ul + t(" · transmit", " · 发射"),
      y: 488,
      off: bs ? !graph.sensing : !graph.ul,
      status: status(bs ? graph.sensing : graph.ul),
    },
  );
  const tx: ModuleId[] = ["udp_input", "ldpc_encode", "ofdm_mod", "radio_tx"];
  if (bs) {
    const xs = [140, 395, 650, 905];
    chain(["radio_rx", "ofdm_demod", "ldpc_decode", "udp_output"], xs, 78);
    chain(tx, xs, 298);
    node("ertm", 395, 188);
    node("recording", 140, 488);
    chain(["sensing_rx", "sensing", "rd"], xs.slice(1), 488);
    edges.push(
      {
        from: "ofdm_demod",
        to: "ertm",
        kind: "timing",
        d: "M395 113 V150",
        x: 503,
        y: 138,
        label: "H_UL[M] + DUTI",
      },
      {
        from: "ertm",
        to: "ldpc_encode",
        kind: "timing",
        d: "M395 223 V260",
        x: 509,
        y: 246,
        label: t("DL timing packet", "下行测量载荷"),
      },
      {
        from: "ofdm_mod",
        to: "sensing",
        kind: "reference",
        d: "M650 333 V450",
        x: 735,
        y: 397,
        label: t("TX reference", "发射参考"),
      },
      { from: "sensing_rx", to: "recording", kind: "data", d: "M294 488 H244", off: !graph.rxTap },
      {
        from: "ofdm_mod",
        to: "recording",
        kind: "reference",
        d: "M616 333 V371 H215 V450",
        x: 410,
        y: 371,
        label: "DD TX",
        off: !props.ddTx,
      },
    );
    if (graph.processedTap)
      edges.push({ from: "sensing", to: "recording", kind: "data", d: "M650 523 V542 H140 V526" });
    if (graph.arq)
      edges.push({
        from: "ldpc_decode",
        to: "ldpc_encode",
        kind: "reference",
        d: "M650 113 V188 H522 V233 H480 V260",
        label: "ACK",
        x: 587,
        y: 188,
      });
    if (graph.prbs) {
      node("measurement", 140, 188);
      edges.push({ from: "measurement", to: "ldpc_encode", kind: "data", d: "M241 188 H262 V245 H318 V260" });
    }
  } else {
    if (graph.arq)
      edges.push({
        from: "ldpc_decode",
        to: "ldpc_encode",
        kind: "reference",
        d: "M753 113 V129 H16 V405 H365 V450",
        label: "ACK",
        x: 162,
        y: 405,
      });
    chain(["radio_rx", "sync", "ofdm_demod", "ldpc_decode", "udp_output"], [115, 320, 525, 730, 935], 78);
    chain(["reference", "sensing", "rd"], [115, 320, 525], 298);
    node("ertm", 825, 298, 234);
    chain(tx, [115, 365, 615, 865], 488);
    if (graph.hardwareSync)
      edges.push({
        from: "ertm",
        to: "sync",
        kind: "timing",
        d: "M942 298 H1034 V16 H370 V40",
        x: 988,
        y: 298,
        label: "OCXO",
      });
    if (props.selected === "sync" || props.selected === "sensing")
      edges.push({
        from: "sync",
        to: "sensing",
        kind: "reference",
        d: "M284 113 V176 H279 V260",
        label: "CFO / SFO",
        x: 222,
        y: 192,
      });
    edges.push(
      {
        from: "ofdm_demod",
        to: "reference",
        kind: "data",
        d: "M478 113 V149 H115 V260",
        x: 246,
        y: 149,
        label: t("Equalized symbols", "均衡符号"),
      },
      {
        from: "ofdm_demod",
        to: "sensing",
        kind: "data",
        d: "M510 113 V194 H320 V260",
        x: 406,
        y: 194,
        label: t("RX grid", "接收符号"),
      },
      {
        from: "ofdm_demod",
        to: "ertm",
        kind: "timing",
        d: "M570 113 V194 H773 V260",
        x: 670,
        y: 194,
        label: "H_DL[N]",
      },
      {
        from: "ldpc_decode",
        to: "ertm",
        kind: "timing",
        d: "M730 113 V149 H891 V260",
        x: 815,
        y: 149,
        label: t("UL report", "上行测量报告"),
      },
      {
        from: "radio_tx",
        to: "ertm",
        kind: "timing",
        d: "M865 453 V336",
        x: 955,
        y: 392,
        label: t("UL timing [M]", "发射时序 [M]"),
      },
      {
        from: "ertm",
        to: "sensing",
        kind: "timing",
        d: "M755 333 V374 H320 V336",
        x: 531,
        y: 374,
        label: t("TO_UE · delay correction", "TO_UE · 时延补偿"),
        off: !graph.absolute,
      },
    );
  }
  return { nodes, edges, lanes };
});
const direct = computed(
  () =>
    new Set(
      plot.value.edges.flatMap((e) =>
        e.from === props.selected ? [e.to] : e.to === props.selected ? [e.from] : [],
      ),
    ),
);
</script>
<template>
  <svg
    class="flow"
    viewBox="0 0 1050 550"
    @wheel.prevent="zoom($event.deltaY > 0 ? 0.92 : 1.08)"
    @pointerdown="
      drag = { x: $event.clientX, y: $event.clientY };
      ($event.currentTarget as SVGSVGElement).setPointerCapture($event.pointerId);
    "
    @pointermove="pan"
    @lostpointercapture="drag = null"
  >
    <defs>
      <marker
        v-for="kind in ['data', 'timing', 'reference']"
        :id="'arrow-' + kind"
        markerWidth="7"
        markerHeight="7"
        refX="6"
        refY="3"
        orient="auto"
      >
        <path d="M0 0 L6 3 L0 6Z" :class="kind" fill="var(--wire)" />
      </marker>
    </defs>
    <g
      :transform="
        'translate(' + dx + ' ' + dy + ') translate(525 275) scale(' + scale + ') translate(-525 -275)'
      "
    >
      <g v-for="lane in plot.lanes" :key="lane.name" :class="{ 'st-inactive': lane.off }">
        <rect
          x="8"
          :y="lane.y - 72"
          :width="!bs && lane.y === 298 ? 626 : 1034"
          height="126"
          rx="14"
          class="lane"
        />
        <text :x="!bs && lane.y === 298 ? 154 : 30" :y="lane.y - 45" class="lane-title">{{ lane.name }}</text>
        <text
          v-if="lane.status"
          :x="!bs && lane.y === 298 ? 610 : 1020"
          :y="lane.y - 45"
          text-anchor="end"
          class="small"
        >
          {{ lane.status }}
        </text>
      </g>
      <g
        v-for="e in plot.edges"
        :key="e.from + e.to"
        :data-edge="e.from + '-' + e.to"
        :class="[
          e.kind,
          {
            unavailable: e.off || !!graph.muted[e.from] || !!graph.muted[e.to],
            traced: e.from === selected || e.to === selected,
          },
        ]"
      >
        <title>{{ names[e.from] }} → {{ names[e.to] }} {{ e.label }}</title>
        <path :d="e.d" class="wire" :marker-end="'url(#arrow-' + e.kind + ')'" />
        <text v-if="e.label" :x="e.x" :y="e.y" dy="0.34em" text-anchor="middle" class="edge-text">
          {{ e.label }}
        </text>
      </g>
      <g
        v-for="n in plot.nodes"
        :key="n.id"
        :transform="'translate(' + n.x + ' ' + n.y + ')'"
        class="st-node"
        :data-module="n.id"
        :data-enabled="!graph.muted[n.id]"
        :aria-label="names[n.id]"
        :aria-pressed="selected === n.id"
        :class="{
          chosen: selected === n.id,
          neighbor: direct.has(n.id),
          inactive: !!graph.muted[n.id],
          timing: n.id === 'ertm',
        }"
        @pointerdown.stop
        @click="emit('select', n.id)"
        @keydown.enter="emit('select', n.id)"
        @keydown.space.prevent="emit('select', n.id)"
        @dblclick="
          scale = 1.6;
          dx = (525 - n.x) * scale;
          dy = (275 - n.y) * scale;
        "
        tabindex="0"
        role="button"
      >
        <title>{{ [names[n.id], subtitle(n.id), profileDetail(n.id)].filter(Boolean).join(" · ") }}</title>
        <rect :x="-n.w / 2" y="-35" :width="n.w" height="70" rx="10" />
        <circle v-if="enabled.includes(n.id)" :cx="-n.w / 2 + 10" cy="-24" r="3.5" class="profiling" />
        <text text-anchor="middle" y="-4">{{ names[n.id] }}</text>
        <text text-anchor="middle" y="19" class="small" :class="{ profiling: !!profileLine(n.id) }">
          {{ profileLine(n.id) || subtitle(n.id) }}
        </text>
      </g>
    </g>
  </svg>
</template>
<style scoped>
.flow .st-node .profiling {
  fill: var(--path-ref);
  font-weight: 650;
  font-variant-numeric: tabular-nums;
}
.data {
  --wire: var(--path-data);
}
.reference {
  --wire: var(--path-ref);
}
.timing {
  --wire: var(--path-time);
}
.flow .wire {
  stroke: var(--wire);
  stroke-width: 2;
  fill: none;
}
.flow .traced .wire {
  stroke-width: 3.4;
}
.flow .reference .wire {
  stroke-dasharray: 6 4;
}
.flow .edge-text {
  fill: var(--wire);
  paint-order: stroke;
  stroke: var(--paper);
  stroke-width: 8px;
  stroke-linejoin: round;
  font-size: 15px;
}
.flow .unavailable {
  opacity: 0.42;
}
.flow .unavailable .wire {
  stroke-dasharray: 4 4;
}
.flow .lane-title {
  fill: var(--muted-color);
  font-size: 15px;
}
.flow .st-inactive .lane {
  stroke-dasharray: 6 5;
  fill-opacity: 0.45;
}
.flow .st-node.timing rect {
  stroke: var(--wire);
}
.flow .st-node.neighbor rect {
  stroke: var(--primary-color);
}
.flow .st-node.inactive rect {
  stroke-dasharray: 6 5;
  fill-opacity: 0.5;
}
.flow .st-node.inactive:not(.chosen):not(:hover) {
  opacity: 0.62;
}
.flow .st-node.chosen rect {
  stroke: var(--primary-color);
  stroke-width: 2;
}
.flow .st-node:focus:not(:focus-visible) {
  outline: none;
}
.flow .st-node:focus-visible {
  outline: 2px solid var(--primary-color);
}
</style>
