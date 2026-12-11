import { useMemo, useState } from "react";
import { AlertTriangle, Info, Zap } from "lucide-react";
import type { GpuSpec } from "../../data/gpus";
import type { KvPrecision, ModelSpec, WeightPrecision } from "../../data/models";
import { getBandwidthById } from "../../data/interconnects";
import { analyzeInferenceRoofline, analyzeSingleSeqPrefill } from "../../core/roofline";
import {
  calculateKvCache,
  type ParallelismMode,
  type RecurrentStatePrecision,
} from "../../core/kvCache";
import { calculateTransferSeconds } from "../../core/bandwidth";
import {
  formatAi,
  formatBytesBinary,
  formatBytesDecimal,
  formatDurationSeconds,
  formatFlops,
  formatFlopsRate,
} from "../../core/format";
import type { Dictionary } from "../../i18n";
import { MetricCard } from "../shared/MetricCard";
import { SegmentedControl } from "../shared/SegmentedControl";

interface RooflineWorkbenchProps {
  model: ModelSpec;
  gpu: GpuSpec;
  gpuCount: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  batchSize: number;
  onChangeBatchSize: (b: number) => void;
  seqLen: number;
  onChangeSeqLen: (s: number) => void;
  parallelismMode: ParallelismMode;
  statePrecision: RecurrentStatePrecision;
  offloadConditionalMemory: boolean;
  includeQuantOverhead: boolean;
  pagedOverheadPct: number;
  t: Dictionary;
}

/** Offload tier IDs derived directly from BANDWIDTH_ENTRIES (single source of truth). */
const OFFLOAD_TIER_DEFS: Array<{ id: string; capByHostDram: boolean }> = [
  { id: "nvlink-c2c-rubin", capByHostDram: false },
  { id: "nvlink-c2c-gb200", capByHostDram: false },
  { id: "pcie-6-x16", capByHostDram: true },
  { id: "ib-xdr-800g", capByHostDram: false },
  { id: "pcie-5-x16", capByHostDram: true },
  { id: "nvme-gen6-single", capByHostDram: false },
  { id: "nvme-gen5-single", capByHostDram: false },
];

function formatXTick(v: number): string {
  if (v >= 1_000_000_000) return `${Math.round(v / 1_000_000_000)}G`;
  if (v >= 1_000_000) return `${Math.round(v / 1_000_000)}M`;
  if (v >= 1_000) return `${Math.round(v / 1_000)}K`;
  return String(v);
}

interface PillBox {
  x: number;
  y: number;
  w: number;
  h: number;
  text: string;
}

function estimatePillWidth(text: string): number {
  let width = 16;
  for (const ch of text) {
    width += ch.charCodeAt(0) > 255 ? 10.5 : 6.4;
  }
  return Math.ceil(width);
}

function boxesOverlap(a: PillBox, b: PillBox, pad = 3): boolean {
  return (
    a.x < b.x + b.w + pad &&
    a.x + a.w + pad > b.x &&
    a.y < b.y + b.h + pad &&
    a.y + a.h + pad > b.y
  );
}

export function RooflineWorkbench({
  model,
  gpu,
  gpuCount,
  weightPrecision,
  kvPrecision,
  batchSize,
  onChangeBatchSize,
  seqLen,
  onChangeSeqLen,
  parallelismMode,
  statePrecision,
  offloadConditionalMemory,
  includeQuantOverhead,
  pagedOverheadPct,
  t,
}: RooflineWorkbenchProps) {
  const [effMode, setEffMode] = useState<"ideal" | "practical">("ideal");
  const [includeTpCommFloor, setIncludeTpCommFloor] = useState(false);

  const computeEff = effMode === "ideal" ? 1.0 : 0.65;
  const bwEff = effMode === "ideal" ? 1.0 : 0.82;

  const analysis = useMemo(
    () =>
      analyzeInferenceRoofline({
        model,
        gpu,
        gpuCount,
        weightPrecision,
        kvPrecision,
        batchSize,
        promptLen: seqLen,
        computeEfficiency: computeEff,
        bandwidthEfficiency: bwEff,
        parallelismMode,
        statePrecision,
        includeQuantScaleOverhead: includeQuantOverhead,
        offloadConditionalMemory,
        includeTpCommFloor,
      }),
    [
      model,
      gpu,
      gpuCount,
      weightPrecision,
      kvPrecision,
      batchSize,
      seqLen,
      computeEff,
      bwEff,
      parallelismMode,
      statePrecision,
      includeQuantOverhead,
      offloadConditionalMemory,
      includeTpCommFloor,
    ]
  );

  // Lightweight single-sequence Prefill estimator (skips redundant 10-point decode batchSweep)
  const singleSeqAnalysis = useMemo(
    () =>
      analyzeSingleSeqPrefill({
        model,
        gpu,
        gpuCount,
        weightPrecision,
        kvPrecision,
        promptLen: seqLen,
        computeEfficiency: computeEff,
        bandwidthEfficiency: bwEff,
        parallelismMode,
        statePrecision,
        includeQuantScaleOverhead: includeQuantOverhead,
        offloadConditionalMemory,
        includeTpCommFloor,
      }),
    [
      model,
      gpu,
      gpuCount,
      weightPrecision,
      kvPrecision,
      seqLen,
      computeEff,
      bwEff,
      parallelismMode,
      statePrecision,
      includeQuantOverhead,
      offloadConditionalMemory,
      includeTpCommFloor,
    ]
  );

  const singleSeqKv = useMemo(
    () =>
      calculateKvCache({
        model,
        seqLen,
        batchSize: 1,
        kvPrecision,
        tpDegree: gpuCount,
        parallelismMode,
        statePrecision,
        pagedOverheadPct,
        prefixReuseRatio: 0,
      }),
    [
      model,
      seqLen,
      kvPrecision,
      gpuCount,
      parallelismMode,
      statePrecision,
      pagedOverheadPct,
    ]
  );

  // Prefix KV Offload tiers derived from BANDWIDTH_ENTRIES, honoring effMode, host DRAM cap, and TTFB latency
  const offloadComparison = useMemo(() => {
    const hostDramEntry = getBandwidthById("host-ddr5");
    const gpusPerHost = Math.min(8, Math.max(1, gpuCount));
    const hostDramPerGpuGbs = hostDramEntry
      ? (effMode === "practical"
          ? hostDramEntry.bwUniGbs * hostDramEntry.effectiveRatio
          : hostDramEntry.bwUniGbs) / gpusPerHost
      : Infinity;

    const recomputeSec = Math.max(1e-9, singleSeqAnalysis.ttftSeconds);
    const kvBytesPerGpu = singleSeqKv.perGpuBytes;

    const rows = OFFLOAD_TIER_DEFS.map(def => {
      const entry = getBandwidthById(def.id);
      if (!entry) return null;
      const baseBw =
        effMode === "practical"
          ? entry.bwUniGbs * entry.effectiveRatio
          : entry.bwUniGbs;
      const effectiveBwGbs = def.capByHostDram
        ? Math.min(baseBw, hostDramPerGpuGbs)
        : baseBw;
      const loadSec = Math.max(
        1e-9,
        calculateTransferSeconds(kvBytesPerGpu, effectiveBwGbs, entry.latencyNs)
      );
      const ratio = recomputeSec / loadSec;
      return {
        id: entry.id,
        name: entry.name,
        effectiveBwGbs,
        latencyLabel: entry.latencyLabel,
        loadSec,
        ratio,
        isFaster: loadSec < recomputeSec,
      };
    }).filter((r): r is NonNullable<typeof r> => Boolean(r));

    const allTimes = [recomputeSec, ...rows.map(r => r.loadSec)];
    const minTime = Math.max(1e-9, Math.min(...allTimes) * 0.45);
    const maxTime = Math.max(minTime * 10, Math.max(...allTimes) * 1.45);
    const logMin = Math.log10(minTime);
    const logMax = Math.log10(maxTime);
    const timeToPct = (sec: number) => {
      const clamped = Math.max(minTime, Math.min(maxTime, sec));
      return ((Math.log10(clamped) - logMin) / Math.max(1e-6, logMax - logMin)) * 100;
    };

    return {
      recomputeSec,
      kvBytesPerGpu,
      recomputePct: timeToPct(recomputeSec),
      rows: rows.map(r => ({
        ...r,
        barPct: timeToPct(r.loadSec),
      })),
    };
  }, [effMode, gpuCount, singleSeqAnalysis.ttftSeconds, singleSeqKv.perGpuBytes]);

  // Log-Log SVG Roofline coordinate system with dynamic X domain & collision-free pill labels
  const SVG_W = 680;
  const SVG_H = 316;
  const PAD = { left: 66, right: 34, top: 34, bottom: 46 };
  const plotW = SVG_W - PAD.left - PAD.right;
  const plotH = SVG_H - PAD.top - PAD.bottom;

  const peakTflops = Math.max(0.001, analysis.totalClusterTflops);
  const attnPeakTflops = Math.max(0.001, analysis.totalClusterAttnTflops);
  const bwTbs = Math.max(0.001, analysis.totalClusterBwTbs);
  const effectiveRidge = peakTflops / bwTbs;
  const attnEffectiveRidge = attnPeakTflops / bwTbs;
  const showSeparateAttnCeiling =
    Math.abs(attnPeakTflops - peakTflops) / Math.max(1e-6, peakTflops) > 0.01;

  const xMin = 0.5;
  const { xMax, xTicks } = useMemo(() => {
    const needed = Math.max(
      effectiveRidge * 2.5,
      attnEffectiveRidge * 2.5,
      analysis.decode.arithmeticIntensity * 1.5,
      analysis.prefill.arithmeticIntensity * 1.25
    );
    const rawExp = Math.max(4, Math.ceil(Math.log10(Math.max(10_000, needed))));
    const expMax = rawExp >= 8 && rawExp % 2 !== 0 ? rawExp + 1 : rawExp;
    const chosenMax = Math.pow(10, expMax);
    const expStep = expMax >= 8 ? 2 : 1;
    const ticks: number[] = [];
    for (let e = 0; e <= expMax; e += expStep) {
      ticks.push(Math.pow(10, e));
    }
    return { xMax: chosenMax, xTicks: ticks };
  }, [
    effectiveRidge,
    attnEffectiveRidge,
    analysis.decode.arithmeticIntensity,
    analysis.prefill.arithmeticIntensity,
  ]);

  const maxCeilingTflops = Math.max(peakTflops, attnPeakTflops);
  const yMax = Math.pow(10, Math.ceil(Math.log10(maxCeilingTflops * 2.2)));
  const yMin = Math.max(0.1, yMax / 1e4);

  const toX = (ai: number) => {
    const clamped = Math.max(xMin, Math.min(xMax, ai));
    return (
      PAD.left +
      ((Math.log10(clamped) - Math.log10(xMin)) /
        (Math.log10(xMax) - Math.log10(xMin))) *
        plotW
    );
  };

  const toY = (tflops: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, tflops));
    return (
      PAD.top +
      plotH -
      ((Math.log10(clamped) - Math.log10(yMin)) /
        (Math.log10(yMax) - Math.log10(yMin))) *
        plotH
    );
  };

  const startAi = Math.max(xMin, yMin / bwTbs);
  const rooflinePath = `${toX(startAi).toFixed(1)},${toY(startAi * bwTbs).toFixed(1)} ${toX(effectiveRidge).toFixed(1)},${toY(peakTflops).toFixed(1)} ${toX(xMax).toFixed(1)},${toY(peakTflops).toFixed(1)}`;
  const attnCeilingPath =
    attnPeakTflops > peakTflops
      ? `${toX(effectiveRidge).toFixed(1)},${toY(peakTflops).toFixed(1)} ${toX(attnEffectiveRidge).toFixed(1)},${toY(attnPeakTflops).toFixed(1)} ${toX(xMax).toFixed(1)},${toY(attnPeakTflops).toFixed(1)}`
      : `${toX(attnEffectiveRidge).toFixed(1)},${toY(attnPeakTflops).toFixed(1)} ${toX(xMax).toFixed(1)},${toY(attnPeakTflops).toFixed(1)}`;

  const yTicks = useMemo(() => {
    const ticks: number[] = [];
    const startExp = Math.ceil(Math.log10(yMin));
    const endExp = Math.floor(Math.log10(yMax));
    for (let e = startExp; e <= endExp; e++) {
      ticks.push(Math.pow(10, e));
    }
    return ticks;
  }, [yMin, yMax]);

  const decodeX = toX(analysis.decode.arithmeticIntensity);
  const decodeY = toY(analysis.decode.attainableTflops);
  const prefillX = toX(analysis.prefill.arithmeticIntensity);
  const prefillY = toY(analysis.prefill.attainableTflops);
  const prefillClamped = analysis.prefill.arithmeticIntensity > xMax;
  const ridgeX = toX(effectiveRidge);
  const attnRidgeX = toX(attnEffectiveRidge);
  const peakY = toY(peakTflops);
  const attnPeakY = toY(attnPeakTflops);

  // Deterministic collision-free pill placement for Peak, Decode, Prefill, and optional Attn Peak
  const pills = useMemo(() => {
    const clampX = (x: number, w: number) =>
      Math.max(PAD.left + 4, Math.min(SVG_W - PAD.right - w, x));
    const clampY = (y: number, h: number) =>
      Math.max(4, Math.min(SVG_H - PAD.bottom - h - 4, y));

    const H = 20;
    const prefillMarkerBox: PillBox = {
      x: prefillX - 9,
      y: prefillY - 9,
      w: 18,
      h: 18,
      text: "",
    };
    const decodeMarkerBox: PillBox = {
      x: decodeX - 9,
      y: decodeY - 9,
      w: 18,
      h: 18,
      text: "",
    };

    // 1. Peak pill: placed in open sky above-left of the ridge knee (never hits right-edge Prefill or ceiling Decode)
    const peakLabel = showSeparateAttnCeiling
      ? t.roofline.gemmPeakPrefix
      : t.roofline.peakPrefix;
    const peakText = `${peakLabel}: ${formatFlopsRate(peakTflops)}`;
    const peakW = estimatePillWidth(peakText);
    const peakX =
      ridgeX - peakW - 8 >= PAD.left + 6
        ? ridgeX - peakW - 8
        : clampX(ridgeX + 8, peakW);
    const peakPill: PillBox = {
      x: clampX(peakX, peakW),
      y: Math.max(4, peakY - H - 8),
      w: peakW,
      h: H,
      text: peakText,
    };

    // 2. Prefill pill: below ceiling aligned inside plateau (or bottom-right if memory-bound)
    const prefillText = `${t.roofline.prefillLabel} (${formatFlopsRate(analysis.prefill.attainableTflops)})${prefillClamped ? " »" : ""}`;
    const prefillW = estimatePillWidth(prefillText);
    const prefillIsCeiling = prefillX >= ridgeX - 4;
    const prefillDefaultX = prefillIsCeiling
      ? clampX(prefillX - prefillW + 2, prefillW)
      : clampX(prefillX + 10, prefillW);
    const prefillPill: PillBox = {
      x: prefillDefaultX,
      y: clampY(prefillY + 12, H),
      w: prefillW,
      h: H,
      text: prefillText,
    };

    // Flip Prefill above ceiling if below-ceiling crosses the rising ridge OR straddles a lower dashed Attention ceiling
    const belowCrossesRidge = prefillIsCeiling && prefillPill.x < ridgeX + 4;
    const belowStraddlesAttnCeiling =
      showSeparateAttnCeiling &&
      prefillY < attnPeakY &&
      prefillPill.y <= attnPeakY + 4 &&
      prefillPill.y + H >= attnPeakY - 4;
    if (belowCrossesRidge || belowStraddlesAttnCeiling) {
      const shiftedX = clampX(
        Math.max(prefillPill.x, peakPill.x + peakPill.w + 8),
        prefillW
      );
      const aboveCandidate: PillBox = {
        ...prefillPill,
        x: shiftedX,
        y: Math.max(4, prefillY - H - 10),
      };
      if (
        !boxesOverlap(aboveCandidate, peakPill, 4) &&
        !boxesOverlap(aboveCandidate, decodeMarkerBox, 2)
      ) {
        prefillPill.x = aboveCandidate.x;
        prefillPill.y = aboveCandidate.y;
      }
    }
    if (boxesOverlap(prefillPill, peakPill, 4)) {
      prefillPill.y = clampY(peakPill.y + H + 6, H);
    }

    // 3. Decode pill: open-space quadrant relative to rising slope or ceiling
    const decodeText = `${t.roofline.decodeLabel} (${formatFlopsRate(analysis.decode.attainableTflops)})`;
    const decodeW = estimatePillWidth(decodeText);
    let decodeXPos: number;
    let decodeYPos: number;
    if (decodeX < ridgeX) {
      // Memory-bound rising slope: prefer bottom-right unless it would cross the vertical ridge guide
      const rightCandidateX = clampX(decodeX + 10, decodeW);
      const crossesRidge = decodeX < ridgeX && rightCandidateX + decodeW > ridgeX - 4;
      if (crossesRidge && decodeX - decodeW - 10 >= PAD.left + 4) {
        // Flip cleanly into open top-left sky above the slope
        decodeXPos = decodeX - decodeW - 10;
        decodeYPos = clampY(decodeY - H - 10, H);
      } else {
        decodeXPos = rightCandidateX;
        decodeYPos = clampY(decodeY + 10, H);
      }
    } else {
      // Compute-bound Decode on ceiling: below ceiling, shifted clear of ridge
      decodeXPos = clampX(Math.max(ridgeX + 6, decodeX - decodeW / 2), decodeW);
      decodeYPos = clampY(decodeY + 12, H);
    }

    const decodePill: PillBox = {
      x: decodeXPos,
      y: decodeYPos,
      w: decodeW,
      h: H,
      text: decodeText,
    };

    // Final pairwise separation: Decode vs Prefill, and Decode vs Peak
    if (boxesOverlap(decodePill, prefillPill, 4)) {
      const lowerY = clampY(prefillPill.y + H + 6, H);
      if (lowerY !== decodePill.y) {
        decodePill.y = lowerY;
      } else {
        decodePill.y = clampY(decodeY - H - 12, H);
      }
    }
    if (boxesOverlap(decodePill, peakPill, 4)) {
      decodePill.y = clampY(decodeY + 12, H);
    }

    // 4. Optional inline Attention Peak badge anchored along the dashed plateau, excluding both data markers
    let attnPill: PillBox | null = null;
    if (showSeparateAttnCeiling) {
      const attnText = `${t.roofline.attnCeilingLabel}: ${formatFlopsRate(attnPeakTflops)}`;
      const attnW = estimatePillWidth(attnText);
      const plateauRightX = clampX(SVG_W - PAD.right - attnW - 2, attnW);
      const plateauStartX = clampX(attnRidgeX + 8, attnW);
      const plateauMidX = clampX((attnRidgeX + SVG_W - PAD.right - attnW) / 2, attnW);
      const aboveAttnY = clampY(attnPeakY - H - 5, H);
      const belowAttnY = clampY(attnPeakY + 6, H);
      const candidates: PillBox[] = [
        { x: plateauRightX, y: aboveAttnY, w: attnW, h: H, text: attnText },
        { x: plateauRightX, y: belowAttnY, w: attnW, h: H, text: attnText },
        { x: plateauStartX, y: belowAttnY, w: attnW, h: H, text: attnText },
        { x: plateauStartX, y: aboveAttnY, w: attnW, h: H, text: attnText },
        { x: plateauMidX, y: belowAttnY, w: attnW, h: H, text: attnText },
        { x: plateauMidX, y: aboveAttnY, w: attnW, h: H, text: attnText },
      ];
      attnPill =
        candidates.find(
          cand =>
            !boxesOverlap(cand, peakPill, 4) &&
            !boxesOverlap(cand, prefillPill, 4) &&
            !boxesOverlap(cand, decodePill, 4) &&
            !boxesOverlap(cand, prefillMarkerBox, 2) &&
            !boxesOverlap(cand, decodeMarkerBox, 2)
        ) ?? null;
    }

    return { peakPill, prefillPill, decodePill, attnPill };
  }, [
    t.roofline.peakPrefix,
    t.roofline.gemmPeakPrefix,
    t.roofline.prefillLabel,
    t.roofline.decodeLabel,
    t.roofline.attnCeilingLabel,
    peakTflops,
    attnPeakTflops,
    showSeparateAttnCeiling,
    peakY,
    attnPeakY,
    ridgeX,
    attnRidgeX,
    prefillX,
    prefillY,
    prefillClamped,
    decodeX,
    decodeY,
    analysis.prefill.attainableTflops,
    analysis.decode.attainableTflops,
    PAD.left,
    PAD.right,
    PAD.bottom,
  ]);

  const maxSeqSliderTokens = Math.min(
    10_485_760,
    Math.max(1_048_576, model.maxContext, seqLen)
  );
  const seqSliderMax = Math.log2(maxSeqSliderTokens);

  return (
    <section className="space-y-6">
      {/* Header */}
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-foreground text-xl font-semibold tracking-tight sm:text-2xl">
            {t.roofline.title}
          </h1>
          <p className="text-muted-foreground mt-1 max-w-3xl text-sm">
            {t.roofline.subtitle}
          </p>
        </div>
        <SegmentedControl
          value={effMode}
          onChange={setEffMode}
          ariaLabel={`${t.roofline.idealBound} / ${t.roofline.practicalTarget}`}
          className="shrink-0 whitespace-nowrap"
          options={[
            { value: "ideal", label: t.roofline.idealBound },
            { value: "practical", label: t.roofline.practicalTarget },
          ]}
        />
      </div>

      {/* Compact Cluster Ceiling Spec + Quick Workload Sliders (no redundant ContextBar repetition) */}
      <div className="bg-surface border-border grid grid-cols-1 gap-4 rounded-lg border p-4 md:grid-cols-12">
        <div className="flex flex-col justify-center gap-2 md:col-span-5">
          <div className="text-muted-foreground flex flex-wrap items-center gap-x-2 gap-y-1 text-xs tabular-nums">
            <span className="text-foreground font-semibold">
              {t.roofline.peakPrefix} {formatFlopsRate(analysis.totalClusterTflops)} (
              {analysis.ridge.effectiveComputePrecision.toUpperCase()})
            </span>
            {showSeparateAttnCeiling && (
              <span>
                · Attn {formatFlopsRate(analysis.totalClusterAttnTflops)} (
                {analysis.attnRidge.effectiveComputePrecision.toUpperCase()})
              </span>
            )}
            <span>· {analysis.totalClusterBwTbs.toFixed(1)} TB/s HBM</span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="text-muted-foreground hover:text-foreground inline-flex cursor-pointer items-center gap-1.5 text-xs">
              <input
                type="checkbox"
                checked={includeTpCommFloor}
                onChange={e => setIncludeTpCommFloor(e.target.checked)}
                className="accent-accent rounded"
              />
              <span>{t.roofline.tpCommToggle}</span>
            </label>
            {includeTpCommFloor && analysis.decode.commTimeSeconds > 0 && (
              <span className="bg-background border-border text-muted-foreground rounded border px-1.5 py-0.5 text-[10px] tabular-nums">
                +{formatDurationSeconds(analysis.decode.commTimeSeconds)}/step
              </span>
            )}
          </div>

          {(analysis.ridge.fallbackFrom || analysis.attnRidge.fallbackFrom) && (
            <div className="text-viz-amber space-y-1 text-[11px]">
              {analysis.ridge.fallbackFrom && (
                <div className="inline-flex items-start gap-1">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  <span>
                    {t.roofline.fallbackWarning}{" "}
                    <strong>
                      {analysis.ridge.effectiveComputePrecision.toUpperCase()}
                    </strong>{" "}
                    ({analysis.ridge.fallbackFrom.toUpperCase()} →{" "}
                    {analysis.ridge.effectiveComputePrecision.toUpperCase()}).
                  </span>
                </div>
              )}
              {analysis.attnRidge.fallbackFrom && (
                <div className="inline-flex items-start gap-1">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  <span>
                    {t.roofline.attnCeilingLabel}: {t.roofline.fallbackWarning}{" "}
                    <strong>
                      {analysis.attnRidge.effectiveComputePrecision.toUpperCase()}
                    </strong>{" "}
                    ({analysis.attnRidge.fallbackFrom.toUpperCase()} →{" "}
                    {analysis.attnRidge.effectiveComputePrecision.toUpperCase()}).
                  </span>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 md:col-span-7">
          <div>
            <div className="flex justify-between text-xs">
              <label htmlFor="roofline-batch-slider" className="text-muted-foreground">
                {t.roofline.batchSizeLabel}
              </label>
              <span className="text-foreground font-semibold tabular-nums">
                B = {batchSize}
              </span>
            </div>
            <input
              id="roofline-batch-slider"
              type="range"
              min={0}
              max={12}
              step={0.1}
              value={Math.min(12, Math.max(0, Math.log2(Math.max(1, batchSize))))}
              onChange={e =>
                onChangeBatchSize(
                  Math.min(
                    4096,
                    Math.max(1, Math.round(Math.pow(2, Number(e.target.value))))
                  )
                )
              }
              className="mt-1.5 w-full"
            />
          </div>
          <div>
            <div className="flex justify-between text-xs">
              <label htmlFor="roofline-seq-slider" className="text-muted-foreground">
                {t.roofline.contextLenLabel}
              </label>
              <span className="text-foreground font-semibold tabular-nums">
                {seqLen.toLocaleString("en-US")} {t.modelKv.tokUnit}
              </span>
            </div>
            <input
              id="roofline-seq-slider"
              type="range"
              min={7}
              max={seqSliderMax}
              step={0.05}
              value={Math.min(
                seqSliderMax,
                Math.max(7, Math.log2(Math.max(128, seqLen)))
              )}
              onChange={e => {
                const exp = Number(e.target.value);
                const next =
                  exp >= seqSliderMax - 0.05
                    ? maxSeqSliderTokens
                    : Math.min(maxSeqSliderTokens, Math.round(Math.pow(2, exp)));
                onChangeSeqLen(next);
              }}
              className="mt-1.5 w-full"
            />
          </div>
        </div>
      </div>

      {/* Host-Offloaded Conditional Memory Engineering Note (PLE / Engram) */}
      {analysis.hostOffloadInfo && (
        <div
          role="note"
          className="bg-viz-cyan/10 border-viz-cyan/30 text-foreground flex items-start gap-2 rounded-lg border px-3.5 py-2.5 text-xs"
        >
          <Info className="text-viz-cyan mt-0.5 size-3.5 shrink-0" />
          <div className="min-w-0 leading-relaxed">
            <span className="text-viz-cyan font-semibold">
              {analysis.hostOffloadInfo.label}
            </span>{" "}
            <span className="text-muted-foreground tabular-nums">
              ({formatBytesBinary(analysis.hostOffloadInfo.hostBytes)}{" "}
              {analysis.hostOffloadInfo.hostTablePrecision.toUpperCase()} ·{" "}
              {analysis.hostOffloadInfo.pcieBwUniGbs.toFixed(0)} GB/s H2D):
            </span>{" "}
            <span>{t.roofline.hostOffloadNote}</span>
          </div>
        </div>
      )}

      {/* 4 Theoretical Bound KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label={t.roofline.ttft}
          value={formatDurationSeconds(analysis.ttftSeconds)}
          sublabel={`${formatFlops(analysis.prefill.flops)} · AI = ${formatAi(analysis.prefill.arithmeticIntensity)} ${t.gpus.opsPerByte}`}
          accentColor="emerald"
          badge={
            <span
              className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold whitespace-nowrap ${
                analysis.prefill.bound === "compute"
                  ? "bg-viz-emerald/15 text-viz-emerald"
                  : "bg-viz-cyan/15 text-viz-cyan"
              }`}
            >
              {analysis.prefill.bound === "compute"
                ? t.roofline.computeBound
                : t.roofline.memoryBound}
            </span>
          }
        />

        <MetricCard
          label={t.roofline.tpot}
          value={
            analysis.tpotMs < 1
              ? `${(analysis.tpotMs * 1000).toFixed(0)} μs`
              : `${analysis.tpotMs.toFixed(2)} ms`
          }
          sublabel={`AI = ${formatAi(analysis.decode.arithmeticIntensity)} ${t.gpus.opsPerByte} · ${formatBytesDecimal(analysis.decode.bytesMoved, 1)}/step`}
          accentColor="orange"
          badge={
            <span
              className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold whitespace-nowrap ${
                analysis.decode.bound === "compute"
                  ? "bg-viz-emerald/15 text-viz-emerald"
                  : "bg-viz-orange/15 text-viz-orange"
              }`}
            >
              {analysis.decode.bound === "compute"
                ? t.roofline.computeBound
                : t.roofline.memoryBound}
            </span>
          }
        />

        <MetricCard
          label={t.roofline.perUserSpeed}
          value={`${analysis.perUserTokPerSec >= 100 ? analysis.perUserTokPerSec.toFixed(0) : analysis.perUserTokPerSec.toFixed(1)} tok/s`}
          sublabel={`1 / TPOT @ B=${batchSize}, S=${seqLen.toLocaleString("en-US")}`}
          accentColor="cyan"
        />

        <MetricCard
          label={t.roofline.clusterThroughput}
          value={`${analysis.totalClusterTokPerSec >= 1000 ? `${(analysis.totalClusterTokPerSec / 1000).toFixed(2)}k` : analysis.totalClusterTokPerSec.toFixed(0)} tok/s`}
          sublabel={`${t.roofline.ridgePoint}: ${effectiveRidge.toFixed(0)} ${t.gpus.opsPerByte}`}
          accentColor="violet"
        />
      </div>

      {/* Main Log-Log SVG Roofline Plot (horizontally scrollable on narrow mobile so labels stay crisp) */}
      <div className="bg-surface border-border rounded-lg border p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-4 text-xs tabular-nums">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <span className="bg-viz-orange inline-block size-2.5 rounded-full" />
              {t.roofline.decodeLabel} (AI=
              {formatAi(analysis.decode.arithmeticIntensity)})
            </span>
            <span className="inline-flex items-center gap-1.5 font-medium">
              <span className="bg-viz-emerald inline-block size-2.5 rounded-full" />
              {t.roofline.prefillLabel} (AI=
              {formatAi(analysis.prefill.arithmeticIntensity)})
            </span>
            <span className="text-muted-foreground inline-flex items-center gap-1.5">
              <span className="border-viz-cyan/60 inline-block w-3 border-t border-dashed" />
              {t.roofline.ridgePoint} = {effectiveRidge.toFixed(0)} {t.gpus.opsPerByte}
            </span>
            {showSeparateAttnCeiling && (
              <span className="text-muted-foreground inline-flex items-center gap-1.5">
                <span className="border-viz-violet inline-block w-3 border-t-2 border-dashed" />
                {t.roofline.attnCeilingLabel} = {formatFlopsRate(attnPeakTflops)} (
                {analysis.attnRidge.effectiveComputePrecision.toUpperCase()})
              </span>
            )}
          </div>
          <span className="text-muted-foreground text-[11px]">
            {t.roofline.logLogScale}
          </span>
        </div>

        <div className="overflow-x-auto">
          <svg
            viewBox={`0 0 ${SVG_W} ${SVG_H}`}
            className="h-auto w-full min-w-[520px]"
            role="img"
            aria-label={t.roofline.title}
          >
            {/* Horizontal grid + Y ticks */}
            {yTicks.map(v => {
              const y = toY(v);
              return (
                <g key={v}>
                  <line
                    x1={PAD.left}
                    y1={y}
                    x2={SVG_W - PAD.right}
                    y2={y}
                    stroke="var(--border)"
                    strokeDasharray="3 3"
                    strokeWidth={1}
                  />
                  <text
                    x={PAD.left - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    fill="var(--muted-foreground)"
                    fontSize={10}
                  >
                    {formatFlopsRate(v, true)}
                  </text>
                </g>
              );
            })}

            {/* Vertical grid + X ticks */}
            {xTicks.map(v => {
              const x = toX(v);
              return (
                <g key={v}>
                  <line
                    x1={x}
                    y1={PAD.top}
                    x2={x}
                    y2={SVG_H - PAD.bottom}
                    stroke="var(--border)"
                    strokeDasharray="3 3"
                    strokeWidth={1}
                  />
                  <text
                    x={x}
                    y={SVG_H - PAD.bottom + 16}
                    textAnchor="middle"
                    fill="var(--muted-foreground)"
                    fontSize={10}
                  >
                    {formatXTick(v)}
                  </text>
                </g>
              );
            })}

            {/* Axes */}
            <line
              x1={PAD.left}
              y1={SVG_H - PAD.bottom}
              x2={SVG_W - PAD.right}
              y2={SVG_H - PAD.bottom}
              stroke="var(--muted-foreground)"
              strokeWidth={1}
              opacity={0.5}
            />
            <line
              x1={PAD.left}
              y1={PAD.top}
              x2={PAD.left}
              y2={SVG_H - PAD.bottom}
              stroke="var(--muted-foreground)"
              strokeWidth={1}
              opacity={0.5}
            />

            {/* Axis Labels */}
            <text
              x={PAD.left + plotW / 2}
              y={SVG_H - 8}
              textAnchor="middle"
              fill="var(--muted-foreground)"
              fontSize={11}
            >
              {t.roofline.xAxisLabel}
            </text>
            <text
              x={16}
              y={PAD.top + plotH / 2}
              textAnchor="middle"
              fill="var(--muted-foreground)"
              fontSize={11}
              transform={`rotate(-90, 16, ${PAD.top + plotH / 2})`}
            >
              {t.roofline.yAxisLabel}
            </text>

            {/* Ridge vertical guide */}
            <line
              x1={ridgeX}
              y1={peakY}
              x2={ridgeX}
              y2={SVG_H - PAD.bottom}
              stroke="var(--viz-cyan)"
              strokeDasharray="4 4"
              strokeWidth={1.2}
              opacity={0.5}
            />

            {/* Roofline Ceiling Curve (Linear GEMM) */}
            <polyline
              fill="none"
              stroke="var(--viz-cyan)"
              strokeWidth={2.5}
              points={rooflinePath}
            />

            {/* Secondary Attention Peak Ceiling Curve (when FlashAttention precision differs from Linear GEMM) */}
            {showSeparateAttnCeiling && (
              <polyline
                fill="none"
                stroke="var(--viz-violet)"
                strokeDasharray="6 4"
                strokeWidth={1.8}
                opacity={0.9}
                points={attnCeilingPath}
              />
            )}

            {/* Decode Point Guide & Marker */}
            <line
              x1={decodeX}
              y1={decodeY}
              x2={decodeX}
              y2={SVG_H - PAD.bottom}
              stroke="var(--viz-orange)"
              strokeDasharray="2 2"
              strokeWidth={1}
            />
            <circle
              cx={decodeX}
              cy={decodeY}
              r={6}
              fill="var(--viz-orange)"
              stroke="var(--background)"
              strokeWidth={2}
            />

            {/* Prefill Point Guide & Marker */}
            <line
              x1={prefillX}
              y1={prefillY}
              x2={prefillX}
              y2={SVG_H - PAD.bottom}
              stroke="var(--viz-emerald)"
              strokeDasharray="2 2"
              strokeWidth={1}
            />
            <circle
              cx={prefillX}
              cy={prefillY}
              r={6}
              fill="var(--viz-emerald)"
              stroke="var(--background)"
              strokeWidth={2}
            />

            {/* Collision-free Pill Labels rendered above curves & markers */}
            <g>
              <rect
                x={pills.peakPill.x}
                y={pills.peakPill.y}
                width={pills.peakPill.w}
                height={pills.peakPill.h}
                rx={4}
                fill="var(--surface)"
                fillOpacity={0.94}
                stroke="var(--viz-cyan)"
                strokeOpacity={0.45}
                strokeWidth={1}
              />
              <text
                x={pills.peakPill.x + pills.peakPill.w / 2}
                y={pills.peakPill.y + 13.5}
                textAnchor="middle"
                fill="var(--viz-cyan)"
                fontSize={10}
                fontWeight={600}
              >
                {pills.peakPill.text}
              </text>
            </g>

            {pills.attnPill && (
              <g>
                <rect
                  x={pills.attnPill.x}
                  y={pills.attnPill.y}
                  width={pills.attnPill.w}
                  height={pills.attnPill.h}
                  rx={4}
                  fill="var(--surface)"
                  fillOpacity={0.94}
                  stroke="var(--viz-violet)"
                  strokeOpacity={0.45}
                  strokeWidth={1}
                />
                <text
                  x={pills.attnPill.x + pills.attnPill.w / 2}
                  y={pills.attnPill.y + 13.5}
                  textAnchor="middle"
                  fill="var(--viz-violet)"
                  fontSize={10}
                  fontWeight={600}
                >
                  {pills.attnPill.text}
                </text>
              </g>
            )}

            <g>
              <rect
                x={pills.decodePill.x}
                y={pills.decodePill.y}
                width={pills.decodePill.w}
                height={pills.decodePill.h}
                rx={4}
                fill="var(--surface)"
                fillOpacity={0.94}
                stroke="var(--viz-orange)"
                strokeOpacity={0.45}
                strokeWidth={1}
              />
              <text
                x={pills.decodePill.x + pills.decodePill.w / 2}
                y={pills.decodePill.y + 13.5}
                textAnchor="middle"
                fill="var(--viz-orange)"
                fontSize={10.5}
                fontWeight={700}
              >
                {pills.decodePill.text}
              </text>
            </g>

            <g>
              <rect
                x={pills.prefillPill.x}
                y={pills.prefillPill.y}
                width={pills.prefillPill.w}
                height={pills.prefillPill.h}
                rx={4}
                fill="var(--surface)"
                fillOpacity={0.94}
                stroke="var(--viz-emerald)"
                strokeOpacity={0.45}
                strokeWidth={1}
              />
              <text
                x={pills.prefillPill.x + pills.prefillPill.w / 2}
                y={pills.prefillPill.y + 13.5}
                textAnchor="middle"
                fill="var(--viz-emerald)"
                fontSize={10.5}
                fontWeight={700}
              >
                {pills.prefillPill.text}
              </text>
            </g>
          </svg>
        </div>
      </div>

      {/* Bottom 2-column: Batch Sweep + KV Offload vs Prefill Recompute */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Batch Scaling Table (keyboard accessible) */}
        <div className="bg-surface border-border rounded-lg border p-4 lg:col-span-6">
          <h2 className="text-foreground mb-3 text-xs font-semibold tracking-wide uppercase">
            {t.roofline.batchSweepTitle}
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-border text-muted-foreground border-b text-[10px] uppercase">
                  <th className="py-1.5 pr-2 font-semibold">{t.roofline.batchCol}</th>
                  <th className="py-1.5 pr-2 text-right font-semibold">
                    {t.roofline.aiCol}
                  </th>
                  <th className="py-1.5 pr-2 text-right font-semibold">
                    {t.roofline.tpotCol}
                  </th>
                  <th className="py-1.5 pr-2 text-right font-semibold">
                    {t.roofline.totalTokCol}
                  </th>
                  <th className="py-1.5 text-right font-semibold">
                    {t.roofline.regimeCol}
                  </th>
                </tr>
              </thead>
              <tbody className="divide-border/60 divide-y">
                {analysis.batchSweep.map(row => {
                  const isCurrent = row.batchSize === batchSize;
                  return (
                    <tr
                      key={row.batchSize}
                      onClick={() => onChangeBatchSize(row.batchSize)}
                      className={`cursor-pointer transition-colors ${
                        isCurrent
                          ? "bg-accent-soft/60 text-foreground font-semibold"
                          : "hover:bg-surface-hover/60"
                      }`}
                    >
                      <td className="py-1.5 pr-2 tabular-nums">
                        <button
                          type="button"
                          onClick={e => {
                            e.stopPropagation();
                            onChangeBatchSize(row.batchSize);
                          }}
                          aria-current={isCurrent ? "true" : undefined}
                          className="text-left hover:underline"
                        >
                          B={row.batchSize}
                        </button>
                      </td>
                      <td className="py-1.5 pr-2 text-right tabular-nums">
                        {formatAi(row.arithmeticIntensity)}
                      </td>
                      <td className="py-1.5 pr-2 text-right tabular-nums">
                        {row.tpotMs < 1
                          ? `${(row.tpotMs * 1000).toFixed(0)} μs`
                          : `${row.tpotMs.toFixed(2)} ms`}
                      </td>
                      <td className="text-viz-cyan py-1.5 pr-2 text-right font-medium tabular-nums">
                        {row.totalTokPerSec >= 1000
                          ? `${(row.totalTokPerSec / 1000).toFixed(2)}k`
                          : row.totalTokPerSec.toFixed(0)}
                      </td>
                      <td className="py-1.5 text-right whitespace-nowrap">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                            row.bound === "compute"
                              ? "bg-viz-emerald/15 text-viz-emerald"
                              : "bg-viz-orange/15 text-viz-orange"
                          }`}
                        >
                          {row.bound === "compute"
                            ? t.roofline.computeTag
                            : t.roofline.memoryTag}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* KV Offload vs Prefill Recompute Breakeven (shared log-scale axis + vertical breakeven line) */}
        <div className="bg-surface border-border rounded-lg border p-4 lg:col-span-6">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h2 className="text-foreground flex items-center gap-1.5 text-xs font-semibold tracking-wide uppercase">
                <Zap className="text-accent size-3.5" />
                <span>{t.roofline.offloadTitle}</span>
              </h2>
              <p className="text-muted-foreground mt-0.5 text-[11px]">
                {t.roofline.offloadSubtitle}
              </p>
            </div>
          </div>

          <div className="bg-background border-border mb-2 flex flex-wrap items-center justify-between gap-2 rounded-md border px-3 py-2 text-xs">
            <div className="min-w-0">
              <span className="text-muted-foreground">
                {t.roofline.recomputePrefill}
              </span>
              <span className="text-muted-foreground ml-1.5 text-[11px] tabular-nums">
                (S={seqLen.toLocaleString("en-US")}, KV=
                {formatBytesDecimal(offloadComparison.kvBytesPerGpu, 1)})
              </span>
            </div>
            <span className="text-viz-emerald shrink-0 font-semibold tabular-nums">
              {formatDurationSeconds(offloadComparison.recomputeSec)}
            </span>
          </div>

          {/* Shared log-scale breakeven ruler indicator */}
          <div className="mb-2 flex items-center justify-between text-[10px]">
            <span className="text-muted-foreground">{t.roofline.offloadTtfbNote}</span>
            <span className="text-viz-emerald inline-flex items-center gap-1 font-medium">
              <span className="border-viz-emerald inline-block h-2.5 border-l border-dashed" />
              {t.roofline.recomputeLineLabel}
            </span>
          </div>

          <div className="space-y-3">
            {offloadComparison.rows.map(tier => (
              <div key={tier.id} className="space-y-1">
                <div className="flex flex-col gap-0.5 text-xs sm:flex-row sm:items-center sm:justify-between sm:gap-2">
                  <span
                    className="text-foreground min-w-0 font-medium sm:truncate"
                    title={`${tier.name} (${tier.effectiveBwGbs.toFixed(1)} GB/s, ${tier.latencyLabel})`}
                  >
                    {tier.name}{" "}
                    <span className="text-muted-foreground text-[10px] whitespace-nowrap tabular-nums">
                      (
                      {tier.effectiveBwGbs >= 100
                        ? tier.effectiveBwGbs.toFixed(0)
                        : tier.effectiveBwGbs.toFixed(1)}{" "}
                      GB/s · {tier.latencyLabel})
                    </span>
                  </span>
                  <div className="flex shrink-0 items-center justify-between gap-2 whitespace-nowrap sm:justify-end">
                    <span className="text-foreground font-semibold tabular-nums">
                      {formatDurationSeconds(tier.loadSec)}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold tabular-nums ${
                        tier.isFaster
                          ? "bg-viz-emerald/15 text-viz-emerald"
                          : "bg-viz-rose/15 text-viz-rose"
                      }`}
                    >
                      {tier.isFaster
                        ? `${tier.ratio.toFixed(1)}× ${t.roofline.fasterThanRecompute}`
                        : `${(1 / tier.ratio).toFixed(1)}× ${t.roofline.slowerThanRecompute}`}
                    </span>
                  </div>
                </div>
                <div className="bg-background relative h-2 w-full overflow-hidden rounded-full">
                  <div
                    className={`h-full rounded-full transition-all duration-200 ${
                      tier.isFaster ? "bg-viz-cyan" : "bg-viz-rose/80"
                    }`}
                    style={{ width: `${Math.max(3, Math.min(100, tier.barPct))}%` }}
                  />
                  {/* Shared vertical Prefill Recompute breakeven guide across all 7 rows */}
                  <div
                    style={{ left: `${offloadComparison.recomputePct}%` }}
                    className="border-viz-emerald pointer-events-none absolute top-0 bottom-0 border-l-2 border-dashed"
                    title={`${t.roofline.recomputePrefill}: ${formatDurationSeconds(offloadComparison.recomputeSec)}`}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
