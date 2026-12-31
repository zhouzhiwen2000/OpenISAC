import { ref } from "vue";
import { editor } from "./editor.js";
export const both = ref(false);
export const useSlice = ref(true);
export const useGrub = ref(false);
export function isolationName(level: number, zh: boolean) {
  return (
    (zh
      ? ["辅助核", "普通核", "隔离核", "深度隔离核"]
      : ["Support", "Standard", "Isolated", "Fully isolated"])[level] ?? "—"
  );
}
export function transport(both = false) {
  const side = editor.state().tab;
  const current = radioPath(side);
  if (!both) return current;
  const other = radioPath(side === "bs" ? "ue" : "bs");
  return { ...current, kernel: current.kernel || other.kernel, dpdk: current.dpdk || other.dpdk };
}
export function usesNetwork(args: string) {
  return /(^|,)\s*(addr\d*|use_dpdk|second_addr)\s*(=|,|$)/.test(args);
}
function radioPath(side: string) {
  const e = editor;
  if ((e.value("radio_backend", side) || "uhd") !== "uhd" || !["bs", "ue"].includes(side))
    return { kernel: false, dpdk: false, network: false };
  const v = Object.fromEntries(e.deviceArgs(side).map((r: any) => [r.key, r.value.trim()]));
  const base = v.device_args || "";
  const paths = [v.tx_device_args || base];
  if (side === "bs") {
    if (e.value("uplink.enabled", side)) paths.push(v["uplink.rx_device_args"] || paths[0]);
    for (const key in v)
      if (key.startsWith("sensing.rx_channels")) paths.push(v[key] || v["sensing.rx_device_args"] || base);
  }
  const ethernet = paths.filter(usesNetwork);
  const dpdk = (x: string) => /(^|,)\s*use_dpdk\s*(=|,|$)/.test(x);
  return { kernel: ethernet.some((x) => !dpdk(x)), dpdk: ethernet.some(dpdk), network: ethernet.length > 0 };
}
export function formatCpu(ids: number[]) {
  const ranges: string[] = [];
  for (let i = 0; i < ids.length; i++) {
    const start = ids[i];
    while (ids[i + 1] === ids[i] + 1) i++;
    ranges.push(start === ids[i] ? String(start) : start + "-" + ids[i]);
  }
  return ranges.join(",");
}

export const coreTypes = ref<Record<number, string>>({});
export function coreName(id: number, zh: boolean) {
  const type = coreTypes.value[id];
  if (type === "performance") return zh ? "大核" : "Performance";
  if (type === "compact") return zh ? "小核" : "Compact";
  if (type === "efficiency") return zh ? "小核" : "Efficiency";
  return "";
}
export function cpuName(id: number, zh: boolean) {
  const kind = coreName(id, zh);
  return "CPU " + id + (kind ? " · " + kind : "");
}
