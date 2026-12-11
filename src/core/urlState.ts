import type { KvPrecision, WeightPrecision } from "../data/models";
import type { ParallelismMode, RecurrentStatePrecision } from "./kvCache";

export type ToolTab = "model-kv" | "gpus" | "bandwidth" | "roofline";

export interface WorkbenchState {
  tab: ToolTab;
  modelId: string;
  gpuId: string;
  gpuCount: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  batchSize: number;
  seqLen: number;
  transferGb: number;
  includeQuantOverhead: boolean;
  prefixReusePct: number;
  pagedOverheadPct: number;
  parallelismMode: ParallelismMode;
  statePrecision: RecurrentStatePrecision;
  offloadConditionalMemory: boolean;
}

export const DEFAULT_WORKBENCH_STATE: WorkbenchState = {
  tab: "model-kv",
  modelId: "deepseek-v4-pro",
  gpuId: "gb300-nvl72",
  gpuCount: 8,
  weightPrecision: "mxfp4",
  kvPrecision: "fp8",
  batchSize: 16,
  seqLen: 16384,
  transferGb: 100,
  includeQuantOverhead: true,
  prefixReusePct: 0,
  pagedOverheadPct: 4,
  parallelismMode: "tp",
  statePrecision: "fp32",
  offloadConditionalMemory: true,
};

const VALID_TABS: ToolTab[] = ["model-kv", "gpus", "bandwidth", "roofline"];
const VALID_W_PREC: WeightPrecision[] = [
  "bf16",
  "fp8",
  "mxfp8",
  "nvfp4",
  "mxfp4",
  "int4",
];
const VALID_KV_PREC: KvPrecision[] = ["bf16", "fp8", "int8", "int4"];
const VALID_PAR_MODES: ParallelismMode[] = ["tp", "dp-ep"];
const VALID_STATE_PREC: RecurrentStatePrecision[] = ["fp32", "bf16"];

export function resolveInitialLocale(
  search: string,
  storedLocale: string | null
): "en" | "zh" {
  const queryLang = new URLSearchParams(search).get("lang");
  if (queryLang === "en" || queryLang === "zh") {
    return queryLang;
  }
  if (storedLocale === "en" || storedLocale === "zh") {
    return storedLocale;
  }
  return "en";
}

export function parseStateFromSearch(search: string): WorkbenchState {
  const params = new URLSearchParams(search);
  const tabRaw = params.get("tab") as ToolTab | null;
  const wRaw = params.get("w") as WeightPrecision | null;
  const kvRaw = params.get("kv") as KvPrecision | null;
  const pmRaw = params.get("pm") as ParallelismMode | null;
  const spRaw = params.get("sp") as RecurrentStatePrecision | null;

  const num = (key: string, fallback: number, min: number, max: number) => {
    const raw = params.get(key);
    if (raw === null || raw.trim() === "") return fallback;
    const v = Number(raw);
    if (!Number.isFinite(v)) return fallback;
    return Math.min(max, Math.max(min, v));
  };

  const bool = (key: string, fallback: boolean) => {
    const raw = params.get(key);
    if (raw === "1" || raw === "true") return true;
    if (raw === "0" || raw === "false") return false;
    return fallback;
  };

  // Normalize orphan ?w=fp32 cleanly to bf16 (unsupported in UI weight control)
  const weightPrecision: WeightPrecision =
    wRaw === "fp32"
      ? "bf16"
      : wRaw && VALID_W_PREC.includes(wRaw)
        ? wRaw
        : DEFAULT_WORKBENCH_STATE.weightPrecision;

  return {
    tab: tabRaw && VALID_TABS.includes(tabRaw) ? tabRaw : DEFAULT_WORKBENCH_STATE.tab,
    modelId: params.get("model") || DEFAULT_WORKBENCH_STATE.modelId,
    gpuId: params.get("gpu") || DEFAULT_WORKBENCH_STATE.gpuId,
    gpuCount: Math.round(num("ngpu", DEFAULT_WORKBENCH_STATE.gpuCount, 1, 1024)),
    weightPrecision,
    kvPrecision:
      kvRaw && VALID_KV_PREC.includes(kvRaw)
        ? kvRaw
        : DEFAULT_WORKBENCH_STATE.kvPrecision,
    batchSize: Math.round(num("bs", DEFAULT_WORKBENCH_STATE.batchSize, 1, 4096)),
    seqLen: Math.round(num("seq", DEFAULT_WORKBENCH_STATE.seqLen, 128, 10_485_760)),
    transferGb: num("xfer", DEFAULT_WORKBENCH_STATE.transferGb, 0.001, 100_000),
    includeQuantOverhead: bool("qo", DEFAULT_WORKBENCH_STATE.includeQuantOverhead),
    prefixReusePct: Math.round(
      num("pr", DEFAULT_WORKBENCH_STATE.prefixReusePct, 0, 95)
    ),
    pagedOverheadPct: Math.round(
      num("po", DEFAULT_WORKBENCH_STATE.pagedOverheadPct, 0, 30)
    ),
    parallelismMode:
      pmRaw && VALID_PAR_MODES.includes(pmRaw)
        ? pmRaw
        : DEFAULT_WORKBENCH_STATE.parallelismMode,
    statePrecision:
      spRaw && VALID_STATE_PREC.includes(spRaw)
        ? spRaw
        : DEFAULT_WORKBENCH_STATE.statePrecision,
    offloadConditionalMemory: bool(
      "off",
      DEFAULT_WORKBENCH_STATE.offloadConditionalMemory
    ),
  };
}

export function serializeStateToSearch(state: WorkbenchState): string {
  const params = new URLSearchParams();
  params.set("tab", state.tab);
  params.set("model", state.modelId);
  params.set("gpu", state.gpuId);
  params.set("ngpu", String(state.gpuCount));
  params.set("w", state.weightPrecision);
  params.set("kv", state.kvPrecision);
  params.set("bs", String(state.batchSize));
  params.set("seq", String(state.seqLen));
  if (state.tab === "bandwidth") {
    params.set("xfer", String(Number(state.transferGb.toFixed(3))));
  }
  if (state.includeQuantOverhead !== DEFAULT_WORKBENCH_STATE.includeQuantOverhead) {
    params.set("qo", state.includeQuantOverhead ? "1" : "0");
  }
  if (state.prefixReusePct !== DEFAULT_WORKBENCH_STATE.prefixReusePct) {
    params.set("pr", String(state.prefixReusePct));
  }
  if (state.pagedOverheadPct !== DEFAULT_WORKBENCH_STATE.pagedOverheadPct) {
    params.set("po", String(state.pagedOverheadPct));
  }
  if (state.parallelismMode !== DEFAULT_WORKBENCH_STATE.parallelismMode) {
    params.set("pm", state.parallelismMode);
  }
  if (state.statePrecision !== DEFAULT_WORKBENCH_STATE.statePrecision) {
    params.set("sp", state.statePrecision);
  }
  if (
    state.offloadConditionalMemory !== DEFAULT_WORKBENCH_STATE.offloadConditionalMemory
  ) {
    params.set("off", state.offloadConditionalMemory ? "1" : "0");
  }
  return `?${params.toString()}`;
}
