import type { GpuSpec } from "../data/gpus";
import type { KvPrecision, ModelSpec, WeightPrecision } from "../data/models";
import { GIB } from "./format";
import {
  calculateWeightsAndActivations,
  type ParallelismMode,
  type WeightAndActivationResult,
} from "./modelParams";

export type { ParallelismMode };

export type RecurrentStatePrecision = "fp32" | "bf16";

export const KV_BYTES_PER_ELEM: Record<KvPrecision, number> = {
  bf16: 2,
  fp8: 1,
  int8: 1,
  int4: 0.5,
};

export const RECURRENT_STATE_BYTES_PER_ELEM: Record<RecurrentStatePrecision, number> = {
  fp32: 4,
  bf16: 2,
};

function safeFinite(v: number | undefined, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

/**
 * Exact integer-head TP sharding factor for `numHeads` across `tp` GPUs:
 * - When `tp >= numHeads`, each GPU stores 1 replicated KV/linear head -> factor = `numHeads`.
 * - When `tp < numHeads`, worst-case GPU stores `ceil(numHeads / tp)` heads -> factor = `numHeads / ceil(numHeads / tp)`.
 */
function effectiveHeadShards(tp: number, numHeads: number): number {
  const h = Math.max(1, Math.round(numHeads));
  if (tp <= 1) return 1;
  if (tp >= h) return h;
  return h / Math.ceil(h / tp);
}

export interface KvCacheInput {
  model: ModelSpec;
  seqLen: number;
  batchSize: number;
  kvPrecision: KvPrecision;
  /** TP degree (or total cluster GPU count when parallelismMode === "dp-ep" and dpDegree is omitted) */
  tpDegree?: number;
  /** Parallelism mode: "tp" shards/replicates across tpDegree; "dp-ep" splits batch across DP-Attention replicas */
  parallelismMode?: ParallelismMode;
  /** Explicit DP-Attention degree when parallelismMode === "dp-ep" (defaults to tpDegree when omitted) */
  dpDegree?: number;
  /** Recurrent state dtype for hybrid linear/SSM/GDN/KDA layers (default "fp32", 4 B/elem) */
  statePrecision?: RecurrentStatePrecision;
  /** PagedAttention fragmentation / block overhead percentage (applied ONLY to variable paged KV, NOT fixed recurrent state) */
  pagedOverheadPct?: number;
  /** Shared prefix ratio across requests in batch (0 to 0.95) */
  prefixReuseRatio?: number;
}

export interface KvCacheResult {
  effectiveBytesPerToken: number;
  marginalBytesPerToken: number;
  bytesPerSequenceRaw: number;
  fixedStateBytesPerSequence: number;
  /** Total batch variable paged KV bytes (including pagedOverheadPct) */
  variableKvBatchBytes: number;
  /** Total batch fixed recurrent state bytes (no paged fragmentation) */
  fixedStateBatchBytes: number;
  totalBatchBytes: number;
  /** Per-GPU variable paged KV bytes */
  variableKvPerGpuBytes: number;
  /** Per-GPU fixed recurrent state bytes */
  fixedStatePerGpuBytes: number;
  perGpuBytes: number;
  isReplicatedAcrossTp: boolean;
  /** True when effectiveTp exceeds numAttentionHeads (cannot cleanly shard Q heads across TP) */
  tpExceedsQueryHeads: boolean;
  effectiveTp: number;
  effectiveDp: number;
  marginalElemsPerToken: number;
  formulaLatex: string;
}

export function calculateKvCache(input: KvCacheInput): KvCacheResult {
  const {
    model,
    seqLen,
    batchSize,
    kvPrecision,
    tpDegree = 1,
    parallelismMode = "tp",
    dpDegree,
    statePrecision = "fp32",
    pagedOverheadPct = 0,
    prefixReuseRatio = 0,
  } = input;

  const bytesPerElem = KV_BYTES_PER_ELEM[kvPrecision];
  const stateBytesPerElem = RECURRENT_STATE_BYTES_PER_ELEM[statePrecision];
  const safeSeq = Math.max(1, safeFinite(seqLen, 1));
  const safeBatch = Math.max(1, safeFinite(batchSize, 1));
  const rawTp = Math.max(1, Math.round(safeFinite(tpDegree, 1)));

  let effectiveTp: number;
  let effectiveDp: number;
  if (parallelismMode === "dp-ep") {
    if (dpDegree !== undefined && Number.isFinite(dpDegree)) {
      effectiveDp = Math.max(1, Math.round(dpDegree));
      effectiveTp = rawTp;
    } else {
      effectiveDp = rawTp;
      effectiveTp = 1;
    }
  } else {
    effectiveTp = rawTp;
    effectiveDp = Math.max(1, Math.round(safeFinite(dpDegree, 1)));
  }

  const reuse = Math.min(0.95, Math.max(0, safeFinite(prefixReuseRatio, 0)));
  const pagedMult = 1 + Math.max(0, safeFinite(pagedOverheadPct, 0)) / 100;
  // Worst-case integer sequence count per DP replica (a single sequence cannot be split across DP replicas)
  const localBatch = Math.ceil(safeBatch / effectiveDp);

  let bytesPerSequenceRaw = 0;
  let marginalElemsPerToken = 0;
  let fixedStateBytesPerSequence = 0;
  let variableKvBatchRaw = 0;
  let variableKvPerGpuRaw = 0;
  let fixedStatePerGpu = 0;
  let isReplicatedAcrossTp = false;
  let formulaLatex = "";

  const mlaReplicatedFlag = effectiveTp > 1;
  const tpExceedsQueryHeads = effectiveTp > Math.max(1, model.numAttentionHeads);

  if (
    model.attentionType === "csa-hca" ||
    (model.attentionType === "mla-shared" &&
      model.kvCompressedElemsPerToken !== undefined)
  ) {
    const dc = safeFinite(model.kvLoraRank, 512);
    const dr = safeFinite(model.qkRopeHeadDim, 64);
    const cachedLayers = safeFinite(model.mlaLayers, model.numLayers);
    marginalElemsPerToken = Math.max(
      1,
      safeFinite(model.kvCompressedElemsPerToken, cachedLayers * (dc + dr))
    );
    const varPerSeq = marginalElemsPerToken * bytesPerElem * safeSeq;
    bytesPerSequenceRaw = varPerSeq;
    variableKvBatchRaw = varPerSeq * (reuse + safeBatch * (1 - reuse));
    variableKvPerGpuRaw = varPerSeq * (reuse + localBatch * (1 - reuse)); // replicated across TP, intra-replica reuse on localBatch
    isReplicatedAcrossTp = mlaReplicatedFlag;
    const tag = model.attentionType === "mla-shared" ? "CED-CSA2" : "CSA/HCA";
    formulaLatex = `\\text{KV}_{\\text{${tag}}} = e_{\\text{eff}} \\cdot b_{\\text{kv}} \\cdot S = ${marginalElemsPerToken} \\cdot ${bytesPerElem}\\,\\text{B} \\cdot S`;
  } else if (model.attentionType === "mla" || model.attentionType === "mla-shared") {
    const dc = safeFinite(model.kvLoraRank, 512);
    const dr = safeFinite(model.qkRopeHeadDim, 64);
    const cachedLayers =
      model.attentionType === "mla-shared"
        ? safeFinite(model.mlaLayers, Math.ceil(model.numLayers / 2))
        : model.numLayers;
    const elemsPerLayer = dc + dr;
    marginalElemsPerToken = cachedLayers * elemsPerLayer;
    const varPerSeq = marginalElemsPerToken * bytesPerElem * safeSeq;
    bytesPerSequenceRaw = varPerSeq;
    variableKvBatchRaw = varPerSeq * (reuse + safeBatch * (1 - reuse));
    variableKvPerGpuRaw = varPerSeq * (reuse + localBatch * (1 - reuse)); // replicated across TP
    isReplicatedAcrossTp = mlaReplicatedFlag;
    formulaLatex =
      model.attentionType === "mla-shared"
        ? `\\text{KV}_{\\text{CED-MLA}} = L_{\\text{enc}} \\cdot (d_c + d_R) \\cdot b_{\\text{kv}} \\cdot S = ${cachedLayers} \\cdot (${dc} + ${dr}) \\cdot ${bytesPerElem}\\,\\text{B} \\cdot S`
        : `\\text{KV}_{\\text{MLA}} = L \\cdot (d_c + d_R) \\cdot b_{\\text{kv}} \\cdot S = ${cachedLayers} \\cdot (${dc} + ${dr}) \\cdot ${bytesPerElem}\\,\\text{B} \\cdot S`;
  } else if (model.attentionType === "hybrid-mla-linear") {
    const dc = safeFinite(model.kvLoraRank, 512);
    const dr = safeFinite(model.qkRopeHeadDim, 64);
    const mlaLayers = safeFinite(model.mlaLayers, Math.floor(model.numLayers / 4));
    const linearLayers = safeFinite(
      model.linearAttentionLayers,
      Math.max(0, model.numLayers - mlaLayers)
    );
    const linearHeads = Math.max(
      1,
      safeFinite(model.linearNumHeads, model.numAttentionHeads)
    );
    const linearElemsPerLayer = safeFinite(
      model.linearStateElementsPerLayer,
      linearHeads * model.headDim * model.headDim
    );
    const convElemsPerLayer = Math.max(0, safeFinite(model.linearConvElemsPerLayer, 0));

    // Recurrent state in FP32 (default 4B) or BF16 (2B); short Conv1D state in BF16 (2B)
    fixedStateBytesPerSequence =
      linearLayers * (linearElemsPerLayer * stateBytesPerElem + convElemsPerLayer * 2);
    marginalElemsPerToken = mlaLayers * (dc + dr);
    const varPerSeq = marginalElemsPerToken * bytesPerElem * safeSeq;
    bytesPerSequenceRaw = varPerSeq + fixedStateBytesPerSequence;

    variableKvBatchRaw = varPerSeq * (reuse + safeBatch * (1 - reuse));
    // MLA latent is replicated across TP, while KDA linear heads shard cleanly across TP
    variableKvPerGpuRaw = varPerSeq * (reuse + localBatch * (1 - reuse));
    const linearTpShards = effectiveHeadShards(effectiveTp, linearHeads);
    fixedStatePerGpu = (localBatch * fixedStateBytesPerSequence) / linearTpShards;
    isReplicatedAcrossTp = mlaReplicatedFlag;
    formulaLatex = `\\text{KV}_{\\text{KDA+MLA}} = L_{\\text{MLA}}(d_c + d_R) b_{\\text{kv}} S + L_{\\text{lin}} \\cdot \\text{State}_{\\text{${statePrecision.toUpperCase()}}}`;
  } else if (model.attentionType === "hybrid-swa") {
    const totalFullLayers = safeFinite(
      model.fullAttentionLayers,
      Math.floor(model.numLayers / 6)
    );
    const totalSwaLayers = safeFinite(
      model.slidingWindowLayers,
      Math.max(0, model.numLayers - totalFullLayers)
    );
    const totalAttnLayers = totalFullLayers + totalSwaLayers;
    const sharedKv = Math.min(
      Math.max(0, safeFinite(model.kvSharedLayers, 0)),
      Math.max(0, totalAttnLayers - 1)
    );
    const cachedFullLayers =
      sharedKv > 0 && totalAttnLayers > 0
        ? Math.max(
            totalFullLayers > 0 ? 1 : 0,
            Math.round(
              totalFullLayers * ((totalAttnLayers - sharedKv) / totalAttnLayers)
            )
          )
        : totalFullLayers;
    const cachedSwaLayers =
      sharedKv > 0 && totalAttnLayers > 0
        ? Math.max(0, totalAttnLayers - sharedKv - cachedFullLayers)
        : totalSwaLayers;

    const window = Math.max(1, safeFinite(model.slidingWindowSize, 1024));
    const swaTokens = Math.min(safeSeq, window);

    const globalKvHeads = Math.max(
      1,
      safeFinite(model.globalNumKvHeads, model.numKvHeads)
    );
    const swaKvHeads = Math.max(1, model.numKvHeads);
    const globalHDim = Math.max(1, safeFinite(model.globalHeadDim, model.headDim));
    const globalKvFactor = model.attentionKEqV ? 1 : 2;
    const globalElemsPerLayer = globalKvFactor * globalKvHeads * globalHDim;
    const swaElemsPerLayer = 2 * swaKvHeads * model.headDim;

    const globalSeqBytes =
      cachedFullLayers * globalElemsPerLayer * bytesPerElem * safeSeq;
    const swaSeqBytes = cachedSwaLayers * swaElemsPerLayer * bytesPerElem * swaTokens;
    bytesPerSequenceRaw = globalSeqBytes + swaSeqBytes;

    // Exact marginal token growth: at safeSeq === window, next token evicts oldest SWA token
    marginalElemsPerToken =
      cachedFullLayers * globalElemsPerLayer +
      (safeSeq < window ? cachedSwaLayers * swaElemsPerLayer : 0);

    // Exact prefix reuse: only tokens inside the trailing SWA window that overlap the shared prefix are reusable
    const sharedPrefixTokens = safeSeq * reuse;
    const uniqueSuffixTokens = safeSeq * (1 - reuse);
    const sharedSwaTokens = Math.max(0, swaTokens - uniqueSuffixTokens);
    const uniqueSwaTokens = swaTokens - sharedSwaTokens;

    const globalBatchRaw =
      cachedFullLayers *
      globalElemsPerLayer *
      bytesPerElem *
      (sharedPrefixTokens + safeBatch * uniqueSuffixTokens);
    const swaBatchRaw =
      cachedSwaLayers *
      swaElemsPerLayer *
      bytesPerElem *
      (sharedSwaTokens + safeBatch * uniqueSwaTokens);

    const globalReplicaRaw =
      cachedFullLayers *
      globalElemsPerLayer *
      bytesPerElem *
      (sharedPrefixTokens + localBatch * uniqueSuffixTokens);
    const swaReplicaRaw =
      cachedSwaLayers *
      swaElemsPerLayer *
      bytesPerElem *
      (sharedSwaTokens + localBatch * uniqueSwaTokens);

    variableKvBatchRaw = globalBatchRaw + swaBatchRaw;
    const globalTpShards = effectiveHeadShards(effectiveTp, globalKvHeads);
    const swaTpShards = effectiveHeadShards(effectiveTp, swaKvHeads);
    variableKvPerGpuRaw =
      globalReplicaRaw / globalTpShards + swaReplicaRaw / swaTpShards;
    isReplicatedAcrossTp =
      effectiveTp > 1 &&
      ((cachedFullLayers > 0 && effectiveTp > globalKvHeads) ||
        (cachedSwaLayers > 0 && effectiveTp > swaKvHeads));

    const isAsymmetric =
      globalKvHeads !== model.numKvHeads ||
      globalHDim !== model.headDim ||
      Boolean(model.attentionKEqV);
    formulaLatex = isAsymmetric
      ? `\\text{KV}_{\\text{SWA}} = b_{\\text{kv}} \\big(${globalKvFactor} L_{\\text{glob}} n_{\\text{kv,g}} d_{h,\\text{g}} S + 2 L_{\\text{swa}} n_{\\text{kv}} d_h \\min(S, W)\\big)`
      : `\\text{KV}_{\\text{SWA}} = 2 \\cdot n_{\\text{kv}} \\cdot d_h \\cdot b_{\\text{kv}} \\cdot \\big(L_{\\text{full}} \\cdot S + L_{\\text{swa}} \\cdot \\min(S, W)\\big)`;
  } else if (model.attentionType === "hybrid-linear") {
    const fullLayers = safeFinite(
      model.fullAttentionLayers,
      Math.floor(model.numLayers / 4)
    );
    const linearLayers = safeFinite(
      model.linearAttentionLayers,
      Math.max(0, model.numLayers - fullLayers)
    );
    const fullKvHeads = Math.max(
      1,
      safeFinite(model.globalNumKvHeads, model.numKvHeads)
    );
    const fullHDim = Math.max(1, safeFinite(model.globalHeadDim, model.headDim));
    const kvFactor = model.attentionKEqV ? 1 : 2;
    const elemsPerFullLayerPerTok = kvFactor * fullKvHeads * fullHDim;

    const linearHeads = Math.max(
      1,
      safeFinite(model.linearNumHeads, model.numAttentionHeads)
    );
    const linearElemsPerLayer = safeFinite(
      model.linearStateElementsPerLayer,
      linearHeads * model.headDim * model.headDim
    );
    const convElemsPerLayer = Math.max(0, safeFinite(model.linearConvElemsPerLayer, 0));

    fixedStateBytesPerSequence =
      linearLayers * (linearElemsPerLayer * stateBytesPerElem + convElemsPerLayer * 2);
    marginalElemsPerToken = fullLayers * elemsPerFullLayerPerTok;
    const varPerSeq = marginalElemsPerToken * bytesPerElem * safeSeq;
    bytesPerSequenceRaw = varPerSeq + fixedStateBytesPerSequence;

    variableKvBatchRaw = varPerSeq * (reuse + safeBatch * (1 - reuse));
    const variableKvReplicaRaw = varPerSeq * (reuse + localBatch * (1 - reuse));
    const fullTpShards = effectiveHeadShards(effectiveTp, fullKvHeads);
    const linearTpShards = effectiveHeadShards(effectiveTp, linearHeads);
    variableKvPerGpuRaw = variableKvReplicaRaw / fullTpShards;
    fixedStatePerGpu = (localBatch * fixedStateBytesPerSequence) / linearTpShards;
    isReplicatedAcrossTp =
      effectiveTp > 1 && fullLayers > 0 && effectiveTp > fullKvHeads;

    formulaLatex = `\\text{KV}_{\\text{Hybrid}} = ${kvFactor} L_{\\text{full}} n_{\\text{kv}} d_h b_{\\text{kv}} S + L_{\\text{lin}} \\cdot \\text{State}_{\\text{${statePrecision.toUpperCase()}}}`;
  } else {
    const kvFactor = model.attentionKEqV ? 1 : 2;
    const cachedLayers = Math.max(
      1,
      model.numLayers - Math.max(0, safeFinite(model.kvSharedLayers, 0))
    );
    const kvHeads = Math.max(1, model.numKvHeads);
    const elemsPerLayerPerTok = kvFactor * kvHeads * model.headDim;
    marginalElemsPerToken = cachedLayers * elemsPerLayerPerTok;
    const varPerSeq = marginalElemsPerToken * bytesPerElem * safeSeq;
    bytesPerSequenceRaw = varPerSeq;
    variableKvBatchRaw = varPerSeq * (reuse + safeBatch * (1 - reuse));
    const variableKvReplicaRaw = varPerSeq * (reuse + localBatch * (1 - reuse));
    const kvTpShards = effectiveHeadShards(effectiveTp, kvHeads);
    variableKvPerGpuRaw = variableKvReplicaRaw / kvTpShards;
    isReplicatedAcrossTp = effectiveTp > 1 && effectiveTp > kvHeads;

    formulaLatex = `\\text{KV} = ${kvFactor} \\cdot L \\cdot n_{\\text{kv}} \\cdot d_h \\cdot b_{\\text{kv}} \\cdot S = ${kvFactor} \\cdot ${cachedLayers} \\cdot ${model.numKvHeads} \\cdot ${model.headDim} \\cdot ${bytesPerElem}\\,\\text{B} \\cdot S`;
  }

  // Apply PagedAttention block fragmentation ONLY to variable paged KV (NOT contiguous fixed recurrent state)
  const variableKvBatchBytes = variableKvBatchRaw * pagedMult;
  const fixedStateBatchBytes = safeBatch * fixedStateBytesPerSequence;
  const totalBatchBytes = variableKvBatchBytes + fixedStateBatchBytes;

  const variableKvPerGpuBytes = variableKvPerGpuRaw * pagedMult;
  const fixedStatePerGpuBytes = fixedStatePerGpu;
  const perGpuBytes = variableKvPerGpuBytes + fixedStatePerGpuBytes;

  return {
    effectiveBytesPerToken: bytesPerSequenceRaw / safeSeq,
    marginalBytesPerToken: marginalElemsPerToken * bytesPerElem,
    bytesPerSequenceRaw,
    fixedStateBytesPerSequence,
    variableKvBatchBytes,
    fixedStateBatchBytes,
    totalBatchBytes,
    variableKvPerGpuBytes,
    fixedStatePerGpuBytes,
    perGpuBytes,
    isReplicatedAcrossTp,
    tpExceedsQueryHeads,
    effectiveTp,
    effectiveDp,
    marginalElemsPerToken,
    formulaLatex,
  };
}

/**
 * Exact sequence-consistent maximum KV cache capacity given a per-GPU HBM KV budget.
 * Accounts for fixed recurrent state, SWA windows, prefix reuse, PagedAttention overhead,
 * asymmetric TP head sharding, and exact integer per-replica packing for DP-Attention replicas.
 */
export function solveMaxKvCapacity(
  kvBudgetPerGpuBytes: number,
  input: Omit<KvCacheInput, "batchSize">
): { maxConcurrentSequences: number; maxTotalTokens: number } {
  if (!Number.isFinite(kvBudgetPerGpuBytes) || kvBudgetPerGpuBytes <= 0) {
    return { maxConcurrentSequences: 0, maxTotalTokens: 0 };
  }

  const safeSeq = Math.max(1, safeFinite(input.seqLen, 1));
  const rawTp = Math.max(1, Math.round(safeFinite(input.tpDegree, 1)));
  const parallelismMode = input.parallelismMode ?? "tp";

  let effectiveTp: number;
  let effectiveDp: number;
  if (parallelismMode === "dp-ep") {
    if (input.dpDegree !== undefined && Number.isFinite(input.dpDegree)) {
      effectiveDp = Math.max(1, Math.round(input.dpDegree));
      effectiveTp = rawTp;
    } else {
      effectiveDp = rawTp;
      effectiveTp = 1;
    }
  } else {
    effectiveTp = rawTp;
    effectiveDp = Math.max(1, Math.round(safeFinite(input.dpDegree, 1)));
  }

  // Solve exact integer capacity on a single DP replica (tpDegree = effectiveTp, dpDegree = 1)
  // so that budget < 1 full sequence always yields 0 and fractional slices never sum across DP replicas.
  const replicaInput: Omit<KvCacheInput, "batchSize"> = {
    ...input,
    seqLen: safeSeq,
    parallelismMode: "tp",
    tpDegree: effectiveTp,
    dpDegree: 1,
  };
  const at1 = calculateKvCache({ ...replicaInput, batchSize: 1 });
  if (!Number.isFinite(at1.perGpuBytes) || at1.perGpuBytes <= 0) {
    return { maxConcurrentSequences: 0, maxTotalTokens: 0 };
  }
  if (kvBudgetPerGpuBytes < at1.perGpuBytes) {
    return { maxConcurrentSequences: 0, maxTotalTokens: 0 };
  }

  const at2 = calculateKvCache({ ...replicaInput, batchSize: 2 });
  // perGpuBytes(b_local) = sharedPrefixPerGpu + b_local * marginalPerSeqPerGpu
  const marginalPerSeqPerGpu = Math.max(0, at2.perGpuBytes - at1.perGpuBytes);
  const sharedPrefixPerGpu = Math.max(0, at1.perGpuBytes - marginalPerSeqPerGpu);

  const maxPerReplica =
    marginalPerSeqPerGpu > 0
      ? Math.floor((kvBudgetPerGpuBytes - sharedPrefixPerGpu) / marginalPerSeqPerGpu)
      : Math.floor(kvBudgetPerGpuBytes / at1.perGpuBytes);

  const safeMaxSeqs = Math.max(0, maxPerReplica) * effectiveDp;
  return {
    maxConcurrentSequences: safeMaxSeqs,
    maxTotalTokens: safeMaxSeqs * safeSeq,
  };
}

export interface ClusterHbmSummaryInput {
  model: ModelSpec;
  gpu: GpuSpec;
  gpuCount: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  batchSize: number;
  seqLen: number;
  includeQuantScaleOverhead?: boolean;
  pagedOverheadPct?: number;
  prefixReuseRatio?: number;
  parallelismMode?: ParallelismMode;
  statePrecision?: RecurrentStatePrecision;
  offloadConditionalMemory?: boolean;
  /** Fraction of HBM reserved for activations, CUDA graphs & runtime (default 0.10 = 10%) */
  runtimeOverheadRatio?: number;
}

export interface ClusterHbmSummaryResult {
  weights: WeightAndActivationResult;
  kv: KvCacheResult;
  perGpuHbmBytes: number;
  runtimeOverheadBytes: number;
  totalPerGpuUsedBytes: number;
  usedPct: number;
  fitsInHbm: boolean;
  kvBudgetPerGpuBytes: number;
  capacity: { maxConcurrentSequences: number; maxTotalTokens: number };
}

/**
 * Single source of truth for per-GPU HBM fit, breakdown, and max concurrency —
 * shared by App.tsx (ContextBar) and ModelKvCalculator.tsx so they never disagree.
 */
export function computeClusterHbmSummary(
  input: ClusterHbmSummaryInput
): ClusterHbmSummaryResult {
  const {
    model,
    gpu,
    gpuCount,
    weightPrecision,
    kvPrecision,
    batchSize,
    seqLen,
    includeQuantScaleOverhead = true,
    pagedOverheadPct = 4,
    prefixReuseRatio = 0,
    parallelismMode = "tp",
    statePrecision = "fp32",
    offloadConditionalMemory = true,
    runtimeOverheadRatio = 0.1,
  } = input;

  const safeGpus = Math.max(1, Math.round(safeFinite(gpuCount, 1)));
  const safeOverheadRatio = Math.min(
    0.5,
    Math.max(0, safeFinite(runtimeOverheadRatio, 0.1))
  );

  const weights = calculateWeightsAndActivations({
    model,
    weightPrecision,
    batchSize,
    includeQuantScaleOverhead,
    gpuCount: safeGpus,
    parallelismMode,
    offloadConditionalMemory,
  });

  const kv = calculateKvCache({
    model,
    seqLen,
    batchSize,
    kvPrecision,
    tpDegree: safeGpus,
    parallelismMode,
    statePrecision,
    pagedOverheadPct,
    prefixReuseRatio,
  });

  const perGpuHbmBytes = Math.max(1, safeFinite(gpu.memoryGb, 1)) * GIB;
  const runtimeOverheadBytes = perGpuHbmBytes * safeOverheadRatio;
  const totalPerGpuUsedBytes =
    weights.perGpuWeightBytes + kv.perGpuBytes + runtimeOverheadBytes;
  const usedPct = (totalPerGpuUsedBytes / perGpuHbmBytes) * 100;
  const fitsInHbm = totalPerGpuUsedBytes <= perGpuHbmBytes;
  const kvBudgetPerGpuBytes = Math.max(
    0,
    perGpuHbmBytes - weights.perGpuWeightBytes - runtimeOverheadBytes
  );

  const capacity = solveMaxKvCapacity(kvBudgetPerGpuBytes, {
    model,
    seqLen,
    kvPrecision,
    tpDegree: safeGpus,
    parallelismMode,
    statePrecision,
    pagedOverheadPct,
    prefixReuseRatio,
  });

  return {
    weights,
    kv,
    perGpuHbmBytes,
    runtimeOverheadBytes,
    totalPerGpuUsedBytes,
    usedPct,
    fitsInHbm,
    kvBudgetPerGpuBytes,
    capacity,
  };
}
