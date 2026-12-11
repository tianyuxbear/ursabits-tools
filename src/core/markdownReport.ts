import type { GpuSpec } from "../data/gpus";
import type { KvPrecision, ModelSpec, WeightPrecision } from "../data/models";
import {
  formatAi,
  formatBytesBinary,
  formatCount,
  formatDurationSeconds,
  formatParams,
} from "./format";
import {
  computeClusterHbmSummary,
  type ClusterHbmSummaryResult,
  type ParallelismMode,
  type RecurrentStatePrecision,
} from "./kvCache";
import { PRECISION_LABELS } from "./modelParams";
import { analyzeInferenceRoofline, type RooflineAnalysisResult } from "./roofline";

export interface SizingReportInput {
  model: ModelSpec;
  gpu: GpuSpec;
  gpuCount: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  batchSize: number;
  seqLen: number;
  parallelismMode?: ParallelismMode;
  statePrecision?: RecurrentStatePrecision;
  includeQuantScaleOverhead?: boolean;
  pagedOverheadPct?: number;
  prefixReuseRatio?: number;
  offloadConditionalMemory?: boolean;
  summary?: ClusterHbmSummaryResult;
  roofline?: RooflineAnalysisResult;
  shareUrl?: string;
  locale?: "en" | "zh";
}

function escapeMdCell(text: string): string {
  return text.replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

/**
 * Generate a crisp GFM Markdown RFC/PR sizing table covering model, cluster,
 * HBM breakdown, max concurrency, Roofline TTFT/TPOT bounds, and canonical share link.
 */
export function buildSizingMarkdownReport(input: SizingReportInput): string {
  const {
    model,
    gpu,
    gpuCount,
    weightPrecision,
    kvPrecision,
    batchSize,
    seqLen,
    parallelismMode = "tp",
    statePrecision = "fp32",
    includeQuantScaleOverhead = true,
    pagedOverheadPct = 4,
    prefixReuseRatio = 0,
    offloadConditionalMemory = true,
    shareUrl,
    locale = "en",
  } = input;

  const summary =
    input.summary ??
    computeClusterHbmSummary({
      model,
      gpu,
      gpuCount,
      weightPrecision,
      kvPrecision,
      batchSize,
      seqLen,
      includeQuantScaleOverhead,
      pagedOverheadPct,
      prefixReuseRatio,
      parallelismMode,
      statePrecision,
      offloadConditionalMemory,
    });

  const roofline =
    input.roofline ??
    analyzeInferenceRoofline({
      model,
      gpu,
      gpuCount,
      weightPrecision,
      kvPrecision,
      batchSize,
      promptLen: seqLen,
      parallelismMode,
      statePrecision,
      includeQuantScaleOverhead,
      offloadConditionalMemory,
    });

  const isZh = locale === "zh";
  const { weights, kv, usedPct, fitsInHbm, capacity } = summary;
  const totalHbmGib = gpu.memoryGb * gpuCount;
  const memLabel = gpu.memoryType.split(" ")[0] || "HBM";
  const hasRecurrentState = kv.fixedStateBytesPerSequence > 0;

  const parLabel =
    parallelismMode === "dp-ep"
      ? `DP-Attn + EP (DP=${kv.effectiveDp}, TP=${kv.effectiveTp}, EP=${gpuCount})`
      : `TP=${kv.effectiveTp}`;

  const precLabel = [
    `W: ${PRECISION_LABELS[weightPrecision]} (${weights.bytesPerParamEffective.toFixed(3)} B/p)`,
    `KV: ${kvPrecision.toUpperCase()}`,
    ...(hasRecurrentState ? [`State: ${statePrecision.toUpperCase()}`] : []),
  ].join(" · ");

  const weightsVal =
    weights.hostOffloadedBytes > 0
      ? `${formatBytesBinary(weights.perGpuWeightBytes)} / GPU (${formatBytesBinary(weights.gpuClusterWeightBytes)} GPU + ${formatBytesBinary(weights.hostOffloadedBytes)} ${weights.hostTablePrecision.toUpperCase()} Host)`
      : `${formatBytesBinary(weights.perGpuWeightBytes)} / GPU (${formatBytesBinary(weights.gpuClusterWeightBytes)} total)`;

  const kvTokDetail = hasRecurrentState
    ? `${formatBytesBinary(kv.marginalBytesPerToken, 1)}/tok + ${formatBytesBinary(kv.fixedStateBytesPerSequence, 1)}/seq`
    : `${formatBytesBinary(kv.marginalBytesPerToken, 1)}/tok`;
  const kvVal = `${kvTokDetail} · Batch ${formatBytesBinary(kv.totalBatchBytes)} (${formatBytesBinary(kv.perGpuBytes)}/GPU${kv.isReplicatedAcrossTp && gpuCount > 1 ? ", TP-replicated" : ""})`;

  const fitStatus = fitsInHbm
    ? isZh
      ? "可容纳 (FITS)"
      : "FITS"
    : isZh
      ? "显存不足 (OOM)"
      : "OOM";
  const hbmVal = `${fitStatus} · ${formatBytesBinary(summary.totalPerGpuUsedBytes)} / ${gpu.memoryGb} GiB (${usedPct.toFixed(1)}%) · Max ${formatCount(capacity.maxConcurrentSequences)} seqs (${formatCount(capacity.maxTotalTokens)} tok)`;

  const tpotStr =
    roofline.tpotMs < 1
      ? `${(roofline.tpotMs * 1000).toFixed(0)} μs`
      : `${roofline.tpotMs.toFixed(2)} ms`;
  const perUserStr =
    roofline.perUserTokPerSec >= 100
      ? `${roofline.perUserTokPerSec.toFixed(0)} tok/s`
      : `${roofline.perUserTokPerSec.toFixed(1)} tok/s`;
  const clusterTokStr =
    roofline.totalClusterTokPerSec >= 1000
      ? `${(roofline.totalClusterTokPerSec / 1000).toFixed(2)}k tok/s`
      : `${roofline.totalClusterTokPerSec.toFixed(0)} tok/s`;

  const boundText = (b: "memory" | "compute") =>
    b === "compute"
      ? isZh
        ? "算力受限"
        : "Compute-bound"
      : isZh
        ? "带宽受限"
        : "Memory-bound";

  const rows: Array<[string, string]> = isZh
    ? [
        [
          "模型",
          `${model.name} (${formatParams(model.totalParamsB)} / ${formatParams(model.activeParamsB)} active · ${model.architectureTag})`,
        ],
        [
          "集群配置",
          `${gpuCount}× ${gpu.name} (${totalHbmGib} GiB ${memLabel} · ${roofline.totalClusterBwTbs.toFixed(1)} TB/s)`,
        ],
        ["并行策略", parLabel],
        ["精度配置", precLabel],
        ["工作负载", `B = ${batchSize} · S = ${seqLen.toLocaleString("en-US")} tok`],
        ["权重显存", weightsVal],
        ["KV / 状态缓存", kvVal],
        ["显存占用与并发上限", hbmVal],
        [
          "Prefill 理论下界 (TTFT)",
          `${formatDurationSeconds(roofline.ttftSeconds)} (${boundText(roofline.prefill.bound)} · AI = ${formatAi(roofline.prefill.arithmeticIntensity)} Ops/B)`,
        ],
        [
          "Decode 理论下界 (TPOT)",
          `${tpotStr} · ${perUserStr}/user · ${clusterTokStr} cluster (${boundText(roofline.decode.bound)} · AI = ${formatAi(roofline.decode.arithmeticIntensity)} Ops/B)`,
        ],
      ]
    : [
        [
          "Model",
          `${model.name} (${formatParams(model.totalParamsB)} / ${formatParams(model.activeParamsB)} active · ${model.architectureTag})`,
        ],
        [
          "Cluster",
          `${gpuCount}× ${gpu.name} (${totalHbmGib} GiB ${memLabel} · ${roofline.totalClusterBwTbs.toFixed(1)} TB/s)`,
        ],
        ["Parallelism", parLabel],
        ["Precision", precLabel],
        ["Workload", `B = ${batchSize} · S = ${seqLen.toLocaleString("en-US")} tok`],
        ["Weights / GPU", weightsVal],
        ["KV / State Cache", kvVal],
        ["HBM Fit & Concurrency", hbmVal],
        [
          "Prefill Bound (TTFT)",
          `${formatDurationSeconds(roofline.ttftSeconds)} (${boundText(roofline.prefill.bound)} · AI = ${formatAi(roofline.prefill.arithmeticIntensity)} Ops/B)`,
        ],
        [
          "Decode Bound (TPOT)",
          `${tpotStr} · ${perUserStr}/user · ${clusterTokStr} cluster (${boundText(roofline.decode.bound)} · AI = ${formatAi(roofline.decode.arithmeticIntensity)} Ops/B)`,
        ],
      ];

  const safeTitleName = model.name.replace(/\r?\n/g, " ");
  const header = isZh
    ? `### 推理显存与性能估算 — ${safeTitleName}`
    : `### Inference Sizing Report — ${safeTitleName}`;
  const colHeader = isZh ? "| 指标 | 估算值 |" : "| Metric | Value |";

  const lines = [
    header,
    "",
    colHeader,
    "| --- | --- |",
    ...rows.map(([k, v]) => `| ${escapeMdCell(k)} | ${escapeMdCell(v)} |`),
  ];

  if (shareUrl) {
    lines.push(
      "",
      isZh
        ? `> 复现配置链接：[ursabits-tools](${shareUrl})`
        : `> Reproducible config: [ursabits-tools](${shareUrl})`
    );
  }

  return lines.join("\n");
}
