import type { BandwidthEntry } from "../data/interconnects";

export type BandwidthDirection = "uni" | "bi";
export type BandwidthMode = "nominal" | "effective";
export type CollectiveOp = "allreduce" | "allgather" | "reducescatter" | "alltoall";

function safeFinite(v: number | undefined, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

export function getDisplayBandwidthGbs(
  entry: BandwidthEntry,
  direction: BandwidthDirection,
  mode: BandwidthMode
): number {
  const base =
    direction === "bi" && entry.duplexMode === "full-duplex"
      ? entry.bwBiGbs
      : entry.bwUniGbs;
  return mode === "effective" ? base * entry.effectiveRatio : base;
}

/**
 * Transfer time (seconds) for moving `bytes` over a link of `bwGbs` (decimal GB/s = 10^9 B/s)
 * plus optional one-way / TTFB startup latency `latencyNs` (alpha + M / BW).
 */
export function calculateTransferSeconds(
  bytes: number,
  bwGbs: number,
  latencyNs = 0
): number {
  if (!Number.isFinite(bytes) || bytes <= 0 || !Number.isFinite(bwGbs) || bwGbs <= 0) {
    return 0;
  }
  const alphaSec = Math.max(0, safeFinite(latencyNs, 0)) * 1e-9;
  return alphaSec + bytes / (bwGbs * 1e9);
}

export interface CollectiveCommInput {
  op: CollectiveOp;
  /** Message tensor size per rank (bytes): AllReduce/ReduceScatter input, AllGather total gathered output, AllToAll local activation tensor */
  tensorBytes: number;
  /** Number of participating ranks N */
  ranks: number;
  /** Per-rank unidirectional link bandwidth in GB/s (e.g. NVLink 4 = 450 GB/s uni; IB NDR = 50 GB/s uni) */
  linkBwUniGbs: number;
  /** Effective efficiency ratio (e.g. 0.82 for NVLink NCCL, 0.88 for IB) */
  efficiency?: number;
  /** Optional one-way wire/hop startup latency in nanoseconds (alpha term; default 0 for pure BW lower bound) */
  latencyNs?: number;
  /** For All-to-All (EP MoE): active experts per token k (default 1 = flat generic All-to-All) */
  topK?: number;
  /** For All-to-All (EP MoE): total routed experts E (used when useDeepEpDedup is enabled) */
  totalExperts?: number;
  /** For All-to-All (EP MoE): include both Dispatch + Combine phases (2× traffic; default false) */
  dispatchCombine?: boolean;
  /** For All-to-All (EP MoE): deduplicate per-destination-rank token copies (DeepEP style) */
  useDeepEpDedup?: boolean;
}

export interface CollectiveCommResult {
  /** Bus bandwidth factor (busbw / algbw) following standard NCCL convention (expanded by EP Top-k / Dispatch+Combine when set) */
  busFactor: number;
  /** Bytes actually transmitted per rank over its outgoing links */
  wireBytesPerRank: number;
  /** Achievable bus bandwidth per rank (GB/s) */
  effectiveBusBwGbs: number;
  /** Achievable algorithm bandwidth (tensorBytes / time) in GB/s */
  effectiveAlgBwGbs: number;
  /** Latency floor alpha component in seconds */
  latencyFloorSeconds: number;
  /** Total transfer time (alpha + wireBytes / BW_eff) in seconds */
  timeSeconds: number;
  formulaLatex: string;
}

/**
 * Exact DeepEP deduplicated expected remote-rank copies per token when routing top-k
 * distinct experts uniformly out of E experts sharded across N ranks (m = E / N per rank):
 *   E[remote_ranks] = (N - 1) * (1 - C(E - m, k) / C(E, k))
 */
function expectedDeepEpRemoteCopies(
  ranks: number,
  totalExperts: number,
  topK: number
): number {
  const m = totalExperts / ranks;
  if (totalExperts - m < topK) {
    return ranks - 1;
  }
  let pMissRank = 1;
  for (let i = 0; i < topK; i++) {
    pMissRank *= (totalExperts - m - i) / (totalExperts - i);
  }
  const pHitRank = Math.max(0, Math.min(1, 1 - pMissRank));
  return (ranks - 1) * pHitRank;
}

/**
 * Standard NCCL / HCCL collective communication cost formulas with optional alpha latency
 * and MoE Expert-Parallel All-to-All Top-k / Dispatch+Combine / DeepEP deduplication:
 * - Ring AllReduce: wire bytes/rank = 2 * (N-1)/N * M  (busbw = 2*(N-1)/N * algbw)
 * - AllGather / ReduceScatter: wire bytes/rank = (N-1)/N * M
 * - All-to-All: wire bytes/rank = phases * k_eff * M  (flat generic: (N-1)/N * M)
 */
export function calculateCollectiveComm(
  input: CollectiveCommInput
): CollectiveCommResult {
  const {
    op,
    tensorBytes,
    ranks,
    linkBwUniGbs,
    efficiency = 0.82,
    latencyNs = 0,
    topK = 1,
    totalExperts,
    dispatchCombine = false,
    useDeepEpDedup = false,
  } = input;

  const n = Math.max(1, Math.round(safeFinite(ranks, 1)));
  const safeBytes = Math.max(0, safeFinite(tensorBytes, 0));
  const safeLinkBw = Math.max(0.001, safeFinite(linkBwUniGbs, 1));
  const safeEff = Math.min(1, Math.max(0.01, safeFinite(efficiency, 0.82)));
  const effBw = Math.max(0.001, safeLinkBw * safeEff);
  const safeLatencyNs = Math.max(0, safeFinite(latencyNs, 0));

  if (n === 1) {
    return {
      busFactor: 0,
      wireBytesPerRank: 0,
      effectiveBusBwGbs: effBw,
      effectiveAlgBwGbs: Infinity,
      latencyFloorSeconds: 0,
      timeSeconds: 0,
      formulaLatex: "N = 1 \\implies t_{\\text{comm}} = 0",
    };
  }

  const ratio = (n - 1) / n;
  const k = Math.max(1, Math.round(safeFinite(topK, 1)));
  const phases = op === "alltoall" && dispatchCombine ? 2 : 1;

  let busFactor: number;
  let epDedupApplied = false;
  if (op === "allreduce") {
    busFactor = 2 * ratio;
  } else if (op === "alltoall") {
    if (
      useDeepEpDedup &&
      totalExperts !== undefined &&
      Number.isFinite(totalExperts) &&
      totalExperts >= k &&
      totalExperts >= n
    ) {
      busFactor = phases * expectedDeepEpRemoteCopies(n, totalExperts, k);
      epDedupApplied = true;
    } else {
      busFactor = phases * k * ratio;
    }
  } else {
    busFactor = ratio;
  }

  const wireBytesPerRank = safeBytes * busFactor;
  const bwTimeSeconds = calculateTransferSeconds(wireBytesPerRank, effBw, 0);

  // Latency alpha term: tree/ring log2(N) hops for AR/AG/RS; 1 switched hop per phase for All-to-All
  const logHops = Math.max(1, Math.ceil(Math.log2(n)));
  const alphaSteps =
    op === "allreduce" ? 2 * logHops : op === "alltoall" ? phases : logHops;
  const latencyFloorSeconds =
    safeBytes > 0 && safeLatencyNs > 0 ? alphaSteps * safeLatencyNs * 1e-9 : 0;

  const timeSeconds = safeBytes > 0 ? latencyFloorSeconds + bwTimeSeconds : 0;

  // Continuous limit at tensorBytes === 0: algbw -> effBw / busFactor, busbw -> effBw
  const effectiveAlgBwGbs =
    timeSeconds > 0
      ? safeBytes / (timeSeconds * 1e9)
      : busFactor > 0
        ? effBw / busFactor
        : Infinity;
  const effectiveBusBwGbs = timeSeconds > 0 ? effectiveAlgBwGbs * busFactor : effBw;

  const alphaLatex = safeLatencyNs > 0 ? " + \\alpha" : "";
  let formulaLatex: string;
  if (op === "allreduce") {
    formulaLatex = `t_{\\text{AllReduce}} = \\frac{2(N-1)}{N} \\cdot \\frac{M}{\\text{BW}_{\\text{eff}}}${alphaLatex}, \\quad \\text{busbw} = \\frac{2(N-1)}{N}\\,\\text{algbw}`;
  } else if (op === "alltoall") {
    if (epDedupApplied) {
      const phasePrefix = phases === 2 ? "2" : "";
      formulaLatex = `t_{\\text{EP-A2A}} = ${phasePrefix}(N-1)\\!\\left(1 - \\frac{\\binom{E-E/N}{k}}{\\binom{E}{k}}\\right) \\cdot \\frac{M}{\\text{BW}_{\\text{eff}}}${alphaLatex}`;
    } else if (k > 1 || phases === 2) {
      const mult = phases === 2 ? `2k` : `k`;
      formulaLatex = `t_{\\text{EP-A2A}} = ${mult}\\frac{N-1}{N} \\cdot \\frac{M}{\\text{BW}_{\\text{eff}}}${alphaLatex}`;
    } else {
      formulaLatex = `t_{\\text{All2All}} = \\frac{N-1}{N} \\cdot \\frac{M}{\\text{BW}_{\\text{eff}}}${alphaLatex}`;
    }
  } else {
    formulaLatex = `t_{\\text{AG/RS}} = \\frac{N-1}{N} \\cdot \\frac{M}{\\text{BW}_{\\text{eff}}}${alphaLatex}`;
  }

  return {
    busFactor,
    wireBytesPerRank,
    effectiveBusBwGbs,
    effectiveAlgBwGbs,
    latencyFloorSeconds,
    timeSeconds,
    formulaLatex,
  };
}
