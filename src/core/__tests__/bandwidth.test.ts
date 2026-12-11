import { describe, expect, it } from "vitest";
import {
  calculateCollectiveComm,
  calculateTransferSeconds,
  getDisplayBandwidthGbs,
} from "../bandwidth";
import { BANDWIDTH_ENTRIES } from "../../data/interconnects";

describe("bandwidth & collective comm (alpha latency, EP All-to-All & edge cases)", () => {
  it("does not double shared HBM/NVMe bandwidth when toggling bidirectional and scales effective mode", () => {
    const hbm = BANDWIDTH_ENTRIES.find(e => e.id === "hbm3e-h200")!;
    const nvlink = BANDWIDTH_ENTRIES.find(e => e.id === "nvlink-4")!;

    expect(getDisplayBandwidthGbs(hbm, "uni", "nominal")).toBe(4800);
    expect(getDisplayBandwidthGbs(hbm, "bi", "nominal")).toBe(4800);
    expect(getDisplayBandwidthGbs(hbm, "uni", "effective")).toBeCloseTo(
      4800 * hbm.effectiveRatio,
      5
    );

    expect(getDisplayBandwidthGbs(nvlink, "uni", "nominal")).toBe(450);
    expect(getDisplayBandwidthGbs(nvlink, "bi", "nominal")).toBe(900);
    expect(getDisplayBandwidthGbs(nvlink, "bi", "effective")).toBeCloseTo(
      900 * nvlink.effectiveRatio,
      5
    );
  });

  it("computes exact Ring AllReduce, AllGather, ReduceScatter, and ranks=1 edge cases", () => {
    const ar = calculateCollectiveComm({
      op: "allreduce",
      tensorBytes: 1e9,
      ranks: 8,
      linkBwUniGbs: 450,
      efficiency: 1.0,
    });
    expect(ar.busFactor).toBeCloseTo(1.75, 6);
    expect(ar.wireBytesPerRank).toBeCloseTo(1.75e9, 0);
    expect(ar.timeSeconds).toBeCloseTo(1.75 / 450, 6);
    expect(ar.effectiveBusBwGbs).toBeCloseTo(450, 6);
    expect(ar.effectiveAlgBwGbs).toBeCloseTo(450 / 1.75, 6);

    const ag = calculateCollectiveComm({
      op: "allgather",
      tensorBytes: 1e9,
      ranks: 8,
      linkBwUniGbs: 450,
      efficiency: 1.0,
    });
    expect(ag.busFactor).toBeCloseTo(0.875, 6);
    expect(ag.timeSeconds).toBeCloseTo(0.875 / 450, 6);

    const rs = calculateCollectiveComm({
      op: "reducescatter",
      tensorBytes: 1e9,
      ranks: 8,
      linkBwUniGbs: 450,
      efficiency: 1.0,
    });
    expect(rs.busFactor).toBeCloseTo(0.875, 6);

    const n1 = calculateCollectiveComm({
      op: "allreduce",
      tensorBytes: 1e9,
      ranks: 1,
      linkBwUniGbs: 450,
    });
    expect(n1.timeSeconds).toBe(0);
    expect(n1.wireBytesPerRank).toBe(0);
    expect(n1.effectiveAlgBwGbs).toBe(Infinity);
  });

  it("models EP All-to-All Top-k dispatch expansion, Dispatch+Combine 2x, and DeepEP deduplication", () => {
    const flat = calculateCollectiveComm({
      op: "alltoall",
      tensorBytes: 128e6,
      ranks: 8,
      linkBwUniGbs: 900,
      efficiency: 1.0,
    });
    expect(flat.wireBytesPerRank).toBeCloseTo(112e6, 0);

    // Naive EP Dispatch (k=8, N=8) -> 8x flat
    const epDispatch = calculateCollectiveComm({
      op: "alltoall",
      tensorBytes: 128e6,
      ranks: 8,
      linkBwUniGbs: 900,
      efficiency: 1.0,
      topK: 8,
      dispatchCombine: false,
    });
    expect(epDispatch.wireBytesPerRank).toBeCloseTo(896e6, 0);

    // Dispatch + Combine (2x)
    const epBoth = calculateCollectiveComm({
      op: "alltoall",
      tensorBytes: 128e6,
      ranks: 8,
      linkBwUniGbs: 900,
      efficiency: 1.0,
      topK: 8,
      dispatchCombine: true,
    });
    expect(epBoth.wireBytesPerRank).toBeCloseTo(1792e6, 0);

    // Exact DeepEP per-rank deduplication (DeepSeek-V3: E=256, k=8, N=8 -> ~593 MB Dispatch)
    const deepEp = calculateCollectiveComm({
      op: "alltoall",
      tensorBytes: 128e6,
      ranks: 8,
      linkBwUniGbs: 900,
      efficiency: 1.0,
      topK: 8,
      totalExperts: 256,
      dispatchCombine: false,
      useDeepEpDedup: true,
    });
    expect(deepEp.wireBytesPerRank).toBeGreaterThan(590e6);
    expect(deepEp.wireBytesPerRank).toBeLessThan(596e6);
  });

  it("applies alpha latency floor and maintains continuous algbw at tensorBytes = 0", () => {
    // 14 KB AllReduce on NVLink 5 with 1.5 us hop latency is latency-bound, not 33 ns
    const tiny = calculateCollectiveComm({
      op: "allreduce",
      tensorBytes: 14336,
      ranks: 8,
      linkBwUniGbs: 900,
      efficiency: 0.82,
      latencyNs: 1500,
    });
    // 2 * ceil(log2(8)) * 1.5 us = 9 us latency floor
    expect(tiny.latencyFloorSeconds).toBeCloseTo(9e-6, 9);
    expect(tiny.timeSeconds).toBeGreaterThan(9e-6);
    expect(tiny.effectiveBusBwGbs).toBeLessThan(10);

    // Continuous limit at tensorBytes = 0: algbw = effBw / busFactor (not effBw!)
    const zero = calculateCollectiveComm({
      op: "allreduce",
      tensorBytes: 0,
      ranks: 8,
      linkBwUniGbs: 450,
      efficiency: 1.0,
    });
    expect(zero.timeSeconds).toBe(0);
    expect(zero.effectiveAlgBwGbs).toBeCloseTo(450 / 1.75, 6);
  });

  it("calculates transfer duration cleanly with optional latencyNs and zero/NaN guards", () => {
    expect(calculateTransferSeconds(50e9, 50)).toBeCloseTo(1.0, 6);
    expect(calculateTransferSeconds(50e9, 50, 50_000)).toBeCloseTo(1.00005, 6);
    expect(calculateTransferSeconds(0, 50)).toBe(0);
    expect(calculateTransferSeconds(50e9, 0)).toBe(0);
    expect(calculateTransferSeconds(Number.NaN, 50)).toBe(0);
  });

  it("handles DeepEP edge boundaries (E - m < k, E < N fallback), 2-phase A2A latency floor, and formulaLatex branches", () => {
    // Boundary: E - m < k -> every remote rank is hit with probability 1 (busFactor = N - 1)
    const denseHit = calculateCollectiveComm({
      op: "alltoall",
      tensorBytes: 1e6,
      ranks: 4,
      linkBwUniGbs: 450,
      efficiency: 1.0,
      topK: 4,
      totalExperts: 4,
      useDeepEpDedup: true,
    });
    expect(denseHit.busFactor).toBeCloseTo(3, 6);
    expect(denseHit.formulaLatex).toContain("\\binom");

    // Fallback when totalExperts < ranks -> standard k*(N-1)/N
    const fallbackEp = calculateCollectiveComm({
      op: "alltoall",
      tensorBytes: 1e6,
      ranks: 16,
      linkBwUniGbs: 450,
      efficiency: 1.0,
      topK: 2,
      totalExperts: 8,
      useDeepEpDedup: true,
    });
    expect(fallbackEp.busFactor).toBeCloseTo(2 * (15 / 16), 6);
    expect(fallbackEp.formulaLatex).toContain("t_{\\text{EP-A2A}}");

    // Dispatch + Combine 2-hop latency floor on alltoall
    const a2aBoth = calculateCollectiveComm({
      op: "alltoall",
      tensorBytes: 1e6,
      ranks: 8,
      linkBwUniGbs: 900,
      latencyNs: 2000,
      dispatchCombine: true,
      topK: 4,
    });
    expect(a2aBoth.latencyFloorSeconds).toBeCloseTo(2 * 2000 * 1e-9, 12);
    expect(a2aBoth.formulaLatex).toContain("2k");
  });
});
