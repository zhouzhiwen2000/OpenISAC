import type { ModuleId, Translate } from "./architecture";

type Recorder = { state: string; mode: string; points: string[] };
export type SensingStatus = {
  channels: number;
  rd: {
    backend: boolean;
    mti: boolean;
    cfar: boolean;
    cutoff: number | null;
    stride: number;
    decimation: number;
  } | null;
  iq: (Recorder | null)[];
};
type Summary = { label: string; detail: string };
type StatusLines = Partial<Record<ModuleId, Summary>>;

// The diagram can follow the live stream without changing a single editor field.
export function sensingView(live: SensingStatus | undefined, t: Translate, running: boolean) {
  const lines: StatusLines = {};
  const taps = new Set<string>();
  const unknown = t("No status", "状态未知");
  if (running && !live) lines.sensing = lines.rd = lines.recording = { label: unknown, detail: unknown };
  if (!live?.channels) return { lines, taps };
  const on = t("On", "开启");
  const off = t("Off", "关闭");
  const rd = live.rd;
  if (rd) {
    const mti = "MTI " + (rd.mti ? on : off) + (rd.mti && rd.cutoff ? " · " + rd.cutoff + " Hz" : "");
    const stride = t("Stride ", "符号步长 ") + rd.stride;
    lines.sensing = {
      label: stride,
      detail: [stride, t("Frame decimation ", "帧抽取 ") + rd.decimation, mti].join(" · "),
    };
    lines.rd = {
      label: rd.backend ? mti : off,
      detail: [
        t("Backend RD ", "后端 RD ") + (rd.backend ? on : off),
        mti,
        ...(rd.backend ? ["CFAR " + (rd.cfar ? on : off)] : []),
      ].join(" · "),
    };
  } else {
    lines.sensing = lines.rd = { label: unknown, detail: unknown };
  }
  const states: Record<string, string> = {
    off,
    "no points": t("No taps", "未选记录点"),
    "write error": t("Write error", "写入失败"),
    armed: t("Armed", "等待触发"),
    scheduled: t("Scheduled", "等待开始"),
    recording: t("Recording", "录制中"),
    waiting: t("Waiting", "等待下一轮"),
    writing: t("Writing", "写盘中"),
    complete: t("Complete", "已完成"),
  };
  const modes: Record<string, string> = {
    continuous: t("Continuous", "连续"),
    triggered: t("Triggered", "触发"),
    single: t("Single", "单次"),
    periodic: t("Periodic", "周期"),
  };
  const status = live.iq.map((ch) => (ch && states[ch.state]) || unknown);
  const detail = live.iq.map((ch, i) => {
    const parts = ["CH" + i, status[i]];
    if (ch && ch.state !== "off") {
      if (ch.state !== "armed" && modes[ch.mode]) parts.push(modes[ch.mode]);
      if (ch.points.length) parts.push(ch.points.join(", "));
      for (const point of ch.points) taps.add(point);
    }
    return parts.join(" · ");
  });
  const count = live.iq.filter((ch) => ch?.state === "recording").length;
  const label =
    new Set(status).size < 2
      ? status[0]
      : count
        ? count + t(" recording", " 路录制中")
        : t("Mixed", "各通道不同");
  lines.recording = { label: label || unknown, detail: detail.join("   /   ") || unknown };
  return { lines, taps };
}
