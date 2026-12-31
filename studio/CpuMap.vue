<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { formatCpu, isolationName, coreName, coreTypes } from "./placement";
const p = defineProps<{
  host: any;
  zh: boolean;
  fields: string[];
  data: Record<string, string>;
  saved?: Record<string, string>;
  plan?: any;
  irq?: "reserve" | "assign";
  effective?: string;
}>();
const emit = defineEmits<{ edit: [name: string, value: string | undefined] }>();
const t = (en: string, cn: string) => (p.zh ? cn : en);
const focus = ref(p.fields[0]);
watch(
  () => p.fields,
  () => {
    if (!p.fields.includes(focus.value)) focus.value = p.fields[0];
  },
);
type CPU = {
  id: number;
  numa: number | null;
  socket: number | null;
  core: number | null;
  online: boolean;
  siblings: number[];
};
const online = computed<CPU[]>(() => p.host.cpus?.filter((c: CPU) => c.online) || []);
const topology = computed(() => {
  const nodes = new Map<string, Map<string, CPU[]>>();
  for (const c of online.value) {
    const node = "Socket " + (c.socket ?? "?") + " · NUMA " + (c.numa ?? "?");
    if (!nodes.has(node)) nodes.set(node, new Map());
    const group = nodes.get(node)!;
    const core = (c.siblings || []).join(",") || String(c.id);
    if (!group.has(core)) group.set(core, []);
    group.get(core)!.push(c);
  }
  return nodes;
});
function live(k: string): string {
  if (p.irq) return p.effective || "";
  if (p.host.groups?.[k]) return formatCpu(p.host.groups[k].effective || []);
  return (p.host.boot || []).find((s: string) => s.startsWith(k + "="))?.slice(k.length + 1) || "";
}
function reference(k: string) {
  if (!p.plan?.isolated_cpus?.length || !p.plan?.system_cpus?.length) return "";
  if (k === "isolcpus") {
    const flags = live(k)
      .split(",")
      .filter((x) => ["managed_irq", "domain", "nohz"].includes(x));
    return [...flags, p.plan.isolated_cpu_spec].join(",");
  }
  return k === "rt-workload.slice"
    ? p.plan.process_cpu_spec
    : k.includes(".")
      ? p.plan.system_cpu_spec
      : p.plan.isolated_cpu_spec;
}
function contains(v: string, id: number) {
  return v.split(",").some((x) => {
    if (!/^\d+(-\d+)?$/.test(x)) return false;
    const [a, b = a] = x.split("-").map(Number);
    return id >= a && id <= b;
  });
}
const selection = computed(() => p.data[focus.value] ?? (p.irq ? "" : live(focus.value)));
function toggle(id: number) {
  const k = focus.value;
  const origin = selection.value;
  const selected = online.value.filter((c) => contains(origin, c.id) !== (id === c.id)).map((c) => c.id);
  const flags =
    k === "isolcpus" && selected.length
      ? origin.split(",").filter((x) => ["managed_irq", "domain", "nohz"].includes(x))
      : [];
  emit("edit", k, [...flags, formatCpu(selected)].join(","));
}
const descriptions = computed<Record<string, string>>(() => ({
  "system.slice": t("System services", "系统服务"),
  "user.slice": t("User sessions", "用户会话"),
  "init.scope": t("System manager", "系统管理进程"),
  "rt-workload.slice": t("Radio programs", "BS / UE 进程"),
  isolcpus: t("Scheduler isolation", "调度隔离"),
  nohz_full: t("Tick suppression", "减少时钟中断"),
  rcu_nocbs: t("Offload RCU callbacks", "移出 RCU 回调"),
}));
</script>
<template>
  <div class="map">
    <div class="legend">
      <b>{{
        irq
          ? irq === "assign"
            ? t("IRQ CPUs", "中断处理核")
            : t("Reserved IRQ CPUs", "IRQ 专用核")
          : t("CPU selection", "CPU 选择")
      }}</b
      ><span v-if="!irq || effective">● {{ t("Effective now", "当前生效") }}</span
      ><span v-if="!irq" class="rec">◆ {{ t("Reference", "生成参考") }}</span
      ><span>{{
        irq
          ? irq === "assign"
            ? t("Filled · allow on all queues", "填色 · 所有队列允许使用")
            : t("Filled · reserve for planning only", "填色 · 仅在分配线程时预留")
          : t("Filled cells · edit", "填色 · 编辑值")
      }}</span>
    </div>
    <div v-if="!irq" class="sets">
      <button v-for="k in fields" :class="{ current: k === focus }" @click="focus = k">
        <b>{{ descriptions[k] }}</b> <small>{{ k }}</small>
        <small>{{ t("Live", "生效") }}　{{ live(k) || "—" }}</small>
        <small v-if="saved && k in saved">{{ t("Written", "已写入") }}　{{ saved[k] || "—" }}</small>
        <small class="rec">{{ t("Reference", "参考") }}　{{ reference(k) || "—" }}</small>
        <small
          >{{ t("Draft", "编辑") }}　{{
            data[k] === "" ? t("Clear", "清空") : (data[k] ?? t("Unchanged", "不变"))
          }}</small
        >
      </button>
    </div>
    <div v-for="[name, cores] in topology" class="node">
      <b>{{ name }}</b>
      <div class="groups">
        <div v-for="[key, cells] in cores" class="physical">
          <small
            :title="t('Physical core ', '物理核 ') + (cells[0].core ?? '?')"
            :data-kind="coreTypes[cells[0].id]"
            >{{ coreName(cells[0].id, zh) || t("Core ", "核 ") + (cells[0].core ?? "?") }}</small
          >
          <button
            v-for="c in cells"
            :aria-label="'CPU ' + c.id"
            :aria-pressed="contains(selection, c.id)"
            :class="{ current: contains(selection, c.id) }"
            @click="toggle(c.id)"
          >
            <span>{{ contains(live(focus), c.id) ? "●" : "" }}</span
            >{{ c.id }}<span class="rec">{{ contains(reference(focus), c.id) ? "◆" : "" }}</span>
          </button>
        </div>
      </div>
    </div>
    <template v-if="!irq">
      <details v-if="plan?.demand.length" class="demand">
        <summary>
          {{ t("Thread demand", "线程需求") }}
          <span
            >{{ t("Isolated", "隔离核") }} {{ plan.isolated_cpu_spec || "—" }} · {{ t("System", "系统核") }}
            {{ plan.system_cpu_spec || "—" }}</span
          >
        </summary>
        <div v-for="item in plan.demand">
          {{ item.role }} · {{ isolationName(item.level, zh) }} ·
          {{ item.cpus.length ? "CPU " + formatCpu(item.cpus) : t("Shortage", "物理核不足") }}
        </div>
      </details>
      <button :disabled="!reference(focus)" @click="emit('edit', focus, reference(focus))">
        {{ t("Use reference for selection", "当前项采用参考") }}
      </button>
      <button :disabled="!reference(focus)" @click="fields.forEach((k) => emit('edit', k, reference(k)))">
        {{ t("Use all references", "全部采用参考") }}
      </button> </template
    ><button @click="fields.forEach((k) => emit('edit', k, undefined))">
      {{ irq === "reserve" ? t("Clear reservation", "取消预留") : t("Reset edits", "撤销编辑") }}
    </button>
  </div>
</template>
<style scoped>
.demand {
  margin: 10px 0;
}
.demand summary {
  cursor: pointer;
}
.demand summary span {
  margin-left: 10px;
  color: var(--muted, #596579);
}
.demand div {
  margin: 4px 0 4px 18px;
}
.legend,
.groups,
.sets {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin: 10px 0;
}
#studio .sets button {
  flex: 1;
  text-align: left;
  border: 1px solid var(--line);
  min-width: 170px;
}
#studio .map button.current {
  border-color: var(--primary-color);
}
small {
  display: block;
  font-size: 12px;
  overflow-wrap: anywhere;
  margin: 4px 0;
}
.rec {
  color: var(--path-ref);
}
.node {
  border-top: 1px solid var(--line);
  padding: 10px 0;
}
.physical {
  background: var(--surface-alt);
  padding: 4px;
  border-radius: 8px;
  text-align: center;
}
#studio .physical button {
  display: block;
  font-size: 13px;
  min-width: 55px;
  padding: 6px 2px;
  margin: 3px;
  background: var(--paper);
}
#studio .physical button.current {
  background: var(--primary-soft);
}
.physical span {
  display: inline-block;
  width: 13px;
  font-size: 10px;
}
</style>
