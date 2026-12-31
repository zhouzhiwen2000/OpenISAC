import type { ModuleId, Translate } from "./architecture";
import type { SensingStatus } from "./sensing";

export type Metric = { rate: number; calls: number; samples: number; mean_us: number | null };
export type ProfileState = {
  profiling?: Record<string, ModuleId[]>;
  programs?: Record<
    string,
    {
      backend: string;
      code: number | null;
      sensing?: SensingStatus;
      profile_ready: boolean;
      metrics: Partial<Record<ModuleId, Metric>>;
    }
  >;
};

export function timing(m: Metric, t: Translate) {
  if (!m.calls) return t("Idle", "空闲");
  const us = m.mean_us;
  const time =
    us == null ? "—" : us >= 1000 ? (us / 1000).toFixed(2) + " ms" : us.toFixed(us < 10 ? 2 : 1) + " µs";
  const rate = m.rate >= 10000 ? (m.rate / 1000).toFixed(1) + "k" : m.rate.toFixed(m.rate < 10 ? 1 : 0);
  return time + " · " + rate + "/s";
}
