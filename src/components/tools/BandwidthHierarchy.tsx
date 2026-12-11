import { useMemo, useState } from "react";
import { AlertTriangle, ArrowLeftRight, Gauge, HardDrive, Pin } from "lucide-react";
import type { GpuSpec } from "../../data/gpus";
import {
  getBandwidthById,
  type BandwidthEntry,
  type BandwidthTier,
} from "../../data/interconnects";
import {
  calculateCollectiveComm,
  calculateTransferSeconds,
  getDisplayBandwidthGbs,
  type BandwidthDirection,
  type BandwidthMode,
  type CollectiveOp,
} from "../../core/bandwidth";
import {
  formatBandwidthGbs,
  formatBytesDecimal,
  formatDurationSeconds,
} from "../../core/format";
import type { Dictionary } from "../../i18n";
import { SegmentedControl } from "../shared/SegmentedControl";
import { MathFormula } from "../shared/MathFormula";
import { NumericInput } from "../shared/NumericInput";

interface BandwidthHierarchyProps {
  entries: BandwidthEntry[];
  transferGb: number;
  onChangeTransferGb: (gb: number) => void;
  activeModelName: string;
  activeWeightsGb: number;
  activeBatchKvGb: number;
  activeSingleSeqKvGb: number;
  selectedGpu: GpuSpec;
  gpuCount: number;
  t: Dictionary;
}

const TIER_STYLES: Record<BandwidthTier, { bar: string; badge: string; dot: string }> =
  {
    memory: {
      bar: "bg-viz-cyan",
      badge: "text-viz-cyan bg-viz-cyan/10 border-viz-cyan/25",
      dot: "bg-viz-cyan",
    },
    "scale-up": {
      bar: "bg-viz-orange",
      badge: "text-viz-orange bg-viz-orange/10 border-viz-orange/25",
      dot: "bg-viz-orange",
    },
    pcie: {
      bar: "bg-viz-cyan/65",
      badge: "text-foreground bg-surface-sunken border-border",
      dot: "bg-viz-cyan/65",
    },
    "scale-out": {
      bar: "bg-viz-orange/70",
      badge: "text-viz-orange bg-viz-orange/8 border-viz-orange/20",
      dot: "bg-viz-orange/70",
    },
    storage: {
      bar: "bg-muted-foreground/75",
      badge: "text-muted-foreground bg-surface-sunken border-border",
      dot: "bg-muted-foreground/75",
    },
  };

/** Ordered collective fabrics derived directly from BANDWIDTH_ENTRIES by ID (single source of truth). */
const COLLECTIVE_FABRIC_DEFS: Array<{ id: string; domainMax: number | null }> = [
  { id: "nvlink-6", domainMax: 72 },
  { id: "ualink-mi450", domainMax: 72 },
  { id: "huawei-ub2", domainMax: 8192 },
  { id: "nvlink-5", domainMax: 72 },
  { id: "tpu-v7-ici", domainMax: 9216 },
  { id: "tpu-v6e-ici", domainMax: 256 },
  { id: "xgmi-4", domainMax: 8 },
  { id: "nvlink-4", domainMax: 8 },
  { id: "hccs-910c", domainMax: 384 },
  { id: "ib-1600g", domainMax: null },
  { id: "ib-xdr-800g", domainMax: null },
  { id: "pcie-5-x16", domainMax: 8 },
  { id: "ib-ndr-400g", domainMax: null },
  { id: "pcie-4-x16", domainMax: 8 },
];

const RANK_PRESETS = [2, 4, 8, 16, 32, 64, 72, 128, 256, 512];
const DECADE_MARKS = [1, 10, 100, 1000, 10000];

function getActiveGpuEntryIds(gpu: GpuSpec, availableIds: Set<string>): Set<string> {
  const ids = new Set<string>();
  const addIfPresent = (candidate: string) => {
    if (availableIds.has(candidate)) {
      ids.add(candidate);
    }
  };

  // 1. Device memory tier (matched strictly to accurate bandwidth entries)
  if (gpu.id === "rubin-vr200") addIfPresent("hbm4-rubin");
  else if (gpu.id === "mi450-mi455x") addIfPresent("hbm4-mi455x");
  else if (
    gpu.id === "gb300-nvl72" ||
    gpu.id === "b300-sxm" ||
    gpu.id === "gb200-nvl72" ||
    gpu.id === "b200-sxm" ||
    gpu.id === "mi355x"
  ) {
    addIfPresent("hbm3e-b200-b300");
  } else if (gpu.id === "tpu-v7-ironwood") {
    addIfPresent("hbm3e-tpu-v7");
  } else if (
    gpu.id === "h200-sxm" ||
    gpu.id === "h20-sxm-141g" ||
    gpu.id === "mi325x"
  ) {
    addIfPresent("hbm3e-h200");
  } else if (
    gpu.id === "ascend-950dt" ||
    gpu.id === "ascend-950pr" ||
    gpu.id === "h20-sxm"
  ) {
    addIfPresent("hizq2-950dt");
  } else if (gpu.id === "h100-sxm" || gpu.id === "h800-sxm") {
    addIfPresent("hbm3-h100");
  } else if (gpu.id === "ascend-910c") {
    addIfPresent("hbm2e-ascend-910c");
  } else if (
    gpu.id === "a100-sxm-80g" ||
    gpu.id === "a800-sxm-80g" ||
    gpu.id.startsWith("ascend-910b") ||
    gpu.id === "tpu-v6e"
  ) {
    addIfPresent("hbm2e-a100");
  } else if (
    gpu.id === "rtx-pro-6000" ||
    gpu.id === "rtx-pro-5000" ||
    gpu.id === "rtx-pro-4500" ||
    gpu.id === "rtx-pro-4000" ||
    gpu.id === "rtx-pro-4000-sff" ||
    gpu.id === "rtx-5090"
  ) {
    addIfPresent("gddr7-5090-pro6000");
  } else if (gpu.id === "dgx-spark-gb10") {
    addIfPresent("lpddr5x-gb10");
  }

  // 2. Scale-up fabric
  const su = gpu.scaleUpType.toLowerCase();
  if (su.includes("nvlink 6")) addIfPresent("nvlink-6");
  else if (su.includes("ualink")) addIfPresent("ualink-mi450");
  else if (su.includes("unifiedbus 2")) addIfPresent("huawei-ub2");
  else if (su.includes("nvlink 5")) addIfPresent("nvlink-5");
  else if (gpu.id === "tpu-v7-ironwood") addIfPresent("tpu-v7-ici");
  else if (gpu.id === "tpu-v6e") addIfPresent("tpu-v6e-ici");
  else if (su.includes("infinity fabric 4")) addIfPresent("xgmi-4");
  else if (su.includes("infinity fabric 3")) addIfPresent("xgmi-3");
  else if (su.includes("capped")) addIfPresent("nvlink-capped-800");
  else if (su.includes("nvlink 4")) addIfPresent("nvlink-4");
  else if (su.includes("nvlink 3")) addIfPresent("nvlink-3");
  else if (gpu.id === "ascend-910c") addIfPresent("hccs-910c");
  else if (gpu.id.startsWith("ascend-910b") && gpu.scaleUpBwBiGbs > 0) {
    addIfPresent("hccs-910b");
  }

  // 3. Host / C2C / PCIe bus
  if (gpu.id === "rubin-vr200") {
    addIfPresent("nvlink-c2c-rubin");
    addIfPresent("pcie-6-x16");
  } else if (gpu.id === "gb300-nvl72" || gpu.id === "gb200-nvl72") {
    addIfPresent("nvlink-c2c-gb200");
  } else if (gpu.id === "dgx-spark-gb10") {
    addIfPresent("nvlink-c2c-gb10");
  } else if (gpu.pcieGen.includes("PCIe 7")) {
    addIfPresent("pcie-7-x16");
  } else if (gpu.pcieGen.includes("PCIe 6")) {
    addIfPresent("pcie-6-x16");
  } else if (gpu.pcieGen.includes("PCIe 5")) {
    addIfPresent("pcie-5-x16");
  } else if (gpu.pcieGen.includes("PCIe 4")) {
    addIfPresent("pcie-4-x16");
  }

  // 4. Scale-out NIC
  const nic = gpu.scaleOutNic?.toLowerCase() ?? "";
  if (nic.includes("1.6t")) addIfPresent("ib-1600g");
  else if (nic.includes("800g")) addIfPresent("ib-xdr-800g");
  else if (nic.includes("400g")) addIfPresent("ib-ndr-400g");
  else if (nic.includes("200g")) addIfPresent("ib-hdr-200g");

  return ids;
}

function getMatchingCollectiveFabricId(gpu: GpuSpec): string {
  const su = gpu.scaleUpType.toLowerCase();
  if (su.includes("nvlink 6")) return "nvlink-6";
  if (su.includes("ualink")) return "ualink-mi450";
  if (su.includes("unifiedbus 2")) return "huawei-ub2";
  if (su.includes("nvlink 5")) return "nvlink-5";
  if (gpu.id === "tpu-v7-ironwood") return "tpu-v7-ici";
  if (gpu.id === "tpu-v6e") return "tpu-v6e-ici";
  if (su.includes("infinity fabric 4")) return "xgmi-4";
  if (su.includes("nvlink 4")) return "nvlink-4";
  if (gpu.id === "ascend-910c") return "hccs-910c";
  const nic = gpu.scaleOutNic?.toLowerCase() ?? "";
  if (nic.includes("1.6t")) return "ib-1600g";
  if (nic.includes("800g")) return "ib-xdr-800g";
  if (nic.includes("400g")) return "ib-ndr-400g";
  if (!gpu.scaleOutNic) {
    if (gpu.pcieGen.includes("PCIe 5")) return "pcie-5-x16";
    if (gpu.pcieGen.includes("PCIe 4")) return "pcie-4-x16";
  }
  return "ib-ndr-400g";
}

function formatDecadeTick(gbs: number, unit: "GB/s" | "Gbps"): string {
  if (unit === "Gbps") {
    const gbps = gbs * 8;
    if (gbps >= 1000) return `${gbps / 1000}T`;
    return `${gbps}G`;
  }
  if (gbs >= 1000) return `${gbs / 1000}K`;
  return String(gbs);
}

export function BandwidthHierarchy({
  entries,
  transferGb,
  onChangeTransferGb,
  activeModelName,
  activeWeightsGb,
  activeBatchKvGb,
  activeSingleSeqKvGb,
  selectedGpu,
  gpuCount,
  t,
}: BandwidthHierarchyProps) {
  const [tierFilter, setTierFilter] = useState<"all" | BandwidthTier>("all");
  const [direction, setDirection] = useState<BandwidthDirection>("uni");
  const [mode, setMode] = useState<BandwidthMode>("nominal");
  const [unit, setUnit] = useState<"GB/s" | "Gbps">("GB/s");
  const [pinActiveGpu, setPinActiveGpu] = useState(true);

  // Collective Comm Estimator state — seeded from active GPU & cluster count (cap lifted to 1024)
  const [collOp, setCollOp] = useState<CollectiveOp>("allreduce");
  const [collRanks, setCollRanks] = useState(() =>
    Math.max(2, Math.min(1024, gpuCount))
  );
  const [collTensorMb, setCollTensorMb] = useState(128);
  const [collFabricId, setCollFabricId] = useState(() =>
    getMatchingCollectiveFabricId(selectedGpu)
  );
  // EP MoE All-to-All options
  const [epTopK, setEpTopK] = useState(1);
  const [epDispatchCombine, setEpDispatchCombine] = useState(false);
  const [epDeepEpDedup, setEpDeepEpDedup] = useState(false);
  const [epTotalExperts, setEpTotalExperts] = useState(() =>
    Math.max(256, Math.min(1024, gpuCount))
  );

  const tierLabels: Record<"all" | BandwidthTier, string> = {
    all: t.bandwidth.tiers.all,
    memory: t.bandwidth.tiers.memory,
    "scale-up": t.bandwidth.tiers.scaleUp,
    pcie: t.bandwidth.tiers.pcie,
    "scale-out": t.bandwidth.tiers.scaleOut,
    storage: t.bandwidth.tiers.storage,
  };

  const availableEntryIds = useMemo(() => new Set(entries.map(e => e.id)), [entries]);

  const activeGpuEntryIds = useMemo(
    () => getActiveGpuEntryIds(selectedGpu, availableEntryIds),
    [selectedGpu, availableEntryIds]
  );

  const collectiveFabrics = useMemo(() => {
    const entryMap = new Map(entries.map(e => [e.id, e]));
    return COLLECTIVE_FABRIC_DEFS.map(def => {
      const entry = entryMap.get(def.id) ?? getBandwidthById(def.id);
      return entry ? { ...def, entry } : null;
    }).filter(
      (x): x is { id: string; domainMax: number | null; entry: BandwidthEntry } =>
        Boolean(x)
    );
  }, [entries]);

  const filteredEntries = useMemo(() => {
    const list =
      tierFilter === "all" ? entries : entries.filter(e => e.tier === tierFilter);
    return [...list].sort((a, b) => {
      if (pinActiveGpu) {
        const aPin = activeGpuEntryIds.has(a.id) ? 1 : 0;
        const bPin = activeGpuEntryIds.has(b.id) ? 1 : 0;
        if (aPin !== bPin) return bPin - aPin;
      }
      return (
        getDisplayBandwidthGbs(b, direction, mode) -
        getDisplayBandwidthGbs(a, direction, mode)
      );
    });
  }, [entries, tierFilter, direction, mode, pinActiveGpu, activeGpuEntryIds]);

  // Log-scale bounds: 0.4 GB/s to 40,000 GB/s (5 decades)
  const LOG_MIN = Math.log10(0.4);
  const LOG_MAX = Math.log10(40000);
  const bwToLogPct = (bw: number) => {
    const clamped = Math.max(0.4, Math.min(40000, bw));
    return ((Math.log10(clamped) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100;
  };

  const payloadBytes = Math.max(0.001, transferGb) * 1e9;

  const selectedFabric =
    collectiveFabrics.find(f => f.id === collFabricId) ?? collectiveFabrics[0];

  const rankOptions = useMemo(() => {
    const set = new Set(RANK_PRESETS);
    if (gpuCount >= 2 && gpuCount <= 1024) set.add(gpuCount);
    if (collRanks >= 2 && collRanks <= 1024) set.add(collRanks);
    return Array.from(set).sort((a, b) => a - b);
  }, [gpuCount, collRanks]);

  const exceedsDomain =
    selectedFabric?.domainMax !== null &&
    selectedFabric?.domainMax !== undefined &&
    collRanks > selectedFabric.domainMax;

  const handleChangeCollRanks = (nextRanks: number) => {
    setCollRanks(nextRanks);
    setEpTotalExperts(prev => Math.max(prev, nextRanks));
  };

  const collectiveResult = useMemo(
    () =>
      calculateCollectiveComm({
        op: collOp,
        tensorBytes: Math.max(0.01, collTensorMb) * 1e6,
        ranks: collRanks,
        linkBwUniGbs: selectedFabric?.entry.bwUniGbs ?? 900,
        efficiency: selectedFabric?.entry.effectiveRatio ?? 0.82,
        latencyNs: selectedFabric?.entry.latencyNs ?? 0,
        topK: collOp === "alltoall" ? epTopK : 1,
        totalExperts:
          collOp === "alltoall" && epDeepEpDedup
            ? Math.max(epTotalExperts, collRanks)
            : undefined,
        dispatchCombine: collOp === "alltoall" ? epDispatchCombine : false,
        useDeepEpDedup: collOp === "alltoall" ? epDeepEpDedup : false,
      }),
    [
      collOp,
      collTensorMb,
      collRanks,
      selectedFabric,
      epTopK,
      epDispatchCombine,
      epDeepEpDedup,
      epTotalExperts,
    ]
  );

  const handleMatchActiveCluster = () => {
    const nextRanks = Math.max(2, Math.min(1024, gpuCount));
    setCollFabricId(getMatchingCollectiveFabricId(selectedGpu));
    handleChangeCollRanks(nextRanks);
  };

  return (
    <section className="space-y-6">
      {/* Section Header */}
      <div>
        <h1 className="text-foreground text-xl font-semibold tracking-tight sm:text-2xl">
          {t.bandwidth.title}
        </h1>
        <p className="text-muted-foreground mt-1 max-w-3xl text-sm">
          {t.bandwidth.subtitle}
        </p>
      </div>

      {/* Hoisted Collective Communication Estimator (above the 52-row Bandwidth Ladder for immediate access) */}
      <div className="bg-surface border-border rounded-lg border p-5">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="text-foreground flex items-center gap-2 text-base font-semibold">
              <ArrowLeftRight className="text-accent size-4" />
              <span>{t.bandwidth.collectiveTitle}</span>
            </h2>
            <p className="text-muted-foreground mt-0.5 text-xs">
              {t.bandwidth.collectiveSubtitle}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleMatchActiveCluster}
              className="border-border bg-background text-muted-foreground hover:border-accent hover:text-accent rounded border px-2 py-0.5 text-[11px] font-medium tabular-nums transition-colors"
            >
              {t.bandwidth.activeGpuHighlightBadge}: {gpuCount}× {selectedGpu.name}
            </button>
            <span className="bg-background border-border text-muted-foreground inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] tabular-nums">
              <Gauge className="text-accent size-3" />
              {t.bandwidth.busFactorLabel}: {collectiveResult.busFactor.toFixed(3)}×
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
          <div className="space-y-3 md:col-span-6">
            <div>
              <span className="text-muted-foreground mb-1 block text-xs font-medium">
                {t.bandwidth.opLabel}
              </span>
              <SegmentedControl
                value={collOp}
                onChange={setCollOp}
                ariaLabel={t.bandwidth.opLabel}
                options={[
                  { value: "allreduce", label: "AllReduce (TP)" },
                  { value: "alltoall", label: "All-to-All (EP)" },
                  { value: "allgather", label: "AllGather" },
                  { value: "reducescatter", label: "ReduceScatter" },
                ]}
              />
            </div>

            {/* Inline EP MoE All-to-All controls */}
            {collOp === "alltoall" && (
              <div className="bg-background/70 border-border space-y-2.5 rounded-md border p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor="ep-topk-input"
                    className="text-muted-foreground text-xs font-medium"
                  >
                    {t.bandwidth.epTopKLabel}
                  </label>
                  <div className="flex items-center gap-1.5">
                    {[1, 2, 6, 8, 16].map(k => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setEpTopK(k)}
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-medium tabular-nums transition-colors ${
                          epTopK === k
                            ? "border-accent bg-accent-soft text-accent"
                            : "border-border bg-surface text-muted-foreground hover:text-foreground"
                        }`}
                      >
                        k={k}
                      </button>
                    ))}
                    <NumericInput
                      id="ep-topk-input"
                      value={epTopK}
                      onChange={setEpTopK}
                      min={1}
                      max={32}
                      integer
                      ariaLabel={t.bandwidth.epTopKLabel}
                      className="bg-surface border-border text-foreground focus:border-accent w-12 rounded border px-1.5 py-0.5 text-right text-xs font-medium"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs">
                  <label className="text-muted-foreground inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={epDispatchCombine}
                      onChange={e => setEpDispatchCombine(e.target.checked)}
                      className="accent-accent rounded"
                    />
                    <span>{t.bandwidth.epDispatchCombineLabel}</span>
                  </label>
                  <label className="text-muted-foreground inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={epDeepEpDedup}
                      onChange={e => setEpDeepEpDedup(e.target.checked)}
                      className="accent-accent rounded"
                    />
                    <span>{t.bandwidth.epDeepEpDedupLabel}</span>
                  </label>
                  {epDeepEpDedup && (
                    <div className="inline-flex items-center gap-1">
                      <span className="text-muted-foreground text-[11px]">E=</span>
                      <NumericInput
                        value={epTotalExperts}
                        onChange={setEpTotalExperts}
                        min={Math.max(collRanks, epTopK)}
                        max={2048}
                        integer
                        ariaLabel={t.bandwidth.totalRoutedExperts}
                        className="bg-surface border-border text-foreground focus:border-accent w-16 rounded border px-1.5 py-0.5 text-right text-[11px] font-medium"
                      />
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label
                  htmlFor="coll-ranks"
                  className="text-muted-foreground mb-1 block text-xs font-medium"
                >
                  {t.bandwidth.ranksLabel}
                </label>
                <select
                  id="coll-ranks"
                  value={collRanks}
                  onChange={e => handleChangeCollRanks(Number(e.target.value))}
                  className="bg-background border-border text-foreground focus:border-accent w-full rounded-md border px-2.5 py-1.5 text-xs font-medium tabular-nums"
                >
                  {rankOptions.map(n => (
                    <option key={n} value={n}>
                      N = {n} {t.bandwidth.ranksOptionSuffix}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label
                  htmlFor="coll-size"
                  className="text-muted-foreground mb-1 block text-xs font-medium"
                >
                  {t.bandwidth.tensorSizeLabel}
                </label>
                <NumericInput
                  id="coll-size"
                  value={collTensorMb}
                  onChange={setCollTensorMb}
                  min={0.1}
                  max={100000}
                  step={16}
                  decimals={1}
                  ariaLabel={t.bandwidth.tensorSizeLabel}
                  className="bg-background border-border text-foreground focus:border-accent w-full rounded-md border px-2.5 py-1.5 text-xs font-medium"
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="coll-fabric"
                className="text-muted-foreground mb-1 block text-xs font-medium"
              >
                {t.bandwidth.fabricLabel}
              </label>
              <select
                id="coll-fabric"
                value={selectedFabric?.id ?? ""}
                onChange={e => setCollFabricId(e.target.value)}
                className="bg-background border-border text-foreground focus:border-accent w-full rounded-md border px-2.5 py-1.5 text-xs font-medium"
              >
                {collectiveFabrics.map(f => (
                  <option key={f.id} value={f.id}>
                    {f.entry.name} ({formatBandwidthGbs(f.entry.bwUniGbs, unit)}{" "}
                    {t.common.uni}) · {t.common.eff}{" "}
                    {(f.entry.effectiveRatio * 100).toFixed(0)}%
                  </option>
                ))}
              </select>
              {exceedsDomain && selectedFabric?.domainMax && (
                <div className="text-viz-amber mt-1.5 flex items-center gap-1.5 text-[11px] tabular-nums">
                  <AlertTriangle className="size-3.5 shrink-0" />
                  <span>
                    {t.bandwidth.domainExceedWarning} ({t.bandwidth.maxDomain}{" "}
                    {selectedFabric.domainMax}×)
                  </span>
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-col justify-between gap-3 md:col-span-6">
            <div className="grid grid-cols-2 gap-3">
              <div className="bg-background border-border rounded-md border p-3">
                <div className="text-muted-foreground text-[11px] uppercase">
                  {t.bandwidth.commTime}
                </div>
                <div className="text-accent mt-1 text-xl font-semibold tabular-nums">
                  {formatDurationSeconds(collectiveResult.timeSeconds)}
                </div>
                {collectiveResult.latencyFloorSeconds > 0 && (
                  <div className="text-muted-foreground mt-0.5 text-[10px] tabular-nums">
                    α = {formatDurationSeconds(collectiveResult.latencyFloorSeconds)}
                  </div>
                )}
              </div>
              <div className="bg-background border-border rounded-md border p-3">
                <div className="text-muted-foreground text-[11px] uppercase">
                  {t.bandwidth.wireBytesRank}
                </div>
                <div className="text-foreground mt-1 text-xl font-semibold tabular-nums">
                  {formatBytesDecimal(collectiveResult.wireBytesPerRank, 1)}
                </div>
              </div>
              <div className="bg-background border-border rounded-md border p-3">
                <div className="text-muted-foreground text-[11px] uppercase">
                  {t.bandwidth.busBw}
                </div>
                <div className="text-viz-emerald mt-1 text-sm font-semibold tabular-nums">
                  {formatBandwidthGbs(collectiveResult.effectiveBusBwGbs, unit)}
                </div>
              </div>
              <div className="bg-background border-border rounded-md border p-3">
                <div className="text-muted-foreground text-[11px] uppercase">
                  {t.bandwidth.algBw}
                </div>
                <div className="text-viz-cyan mt-1 text-sm font-semibold tabular-nums">
                  {formatBandwidthGbs(collectiveResult.effectiveAlgBwGbs, unit)}
                </div>
              </div>
            </div>

            <div className="bg-background border-border rounded-md border px-3 py-2 text-xs">
              <MathFormula latex={collectiveResult.formulaLatex} />
            </div>
          </div>
        </div>
      </div>

      {/* Bandwidth Ladder Controls Bar */}
      <div className="bg-surface border-border space-y-4 rounded-lg border p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Tier Pills + Pin Active GPU toggle */}
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              ["all", "memory", "scale-up", "pcie", "scale-out", "storage"] as const
            ).map(tier => (
              <button
                key={tier}
                type="button"
                aria-pressed={tierFilter === tier}
                onClick={() => setTierFilter(tier)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                  tierFilter === tier
                    ? "border-accent bg-accent-soft text-accent"
                    : "border-border bg-background text-muted-foreground hover:text-foreground"
                }`}
              >
                {tier !== "all" && (
                  <span
                    className={`inline-block size-2 rounded-full ${TIER_STYLES[tier].dot}`}
                  />
                )}
                <span>{tierLabels[tier]}</span>
              </button>
            ))}

            <button
              type="button"
              aria-pressed={pinActiveGpu}
              onClick={() => setPinActiveGpu(v => !v)}
              title={selectedGpu.name}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                pinActiveGpu
                  ? "border-viz-cyan/50 bg-viz-cyan/10 text-viz-cyan"
                  : "border-border bg-background text-muted-foreground hover:text-foreground"
              }`}
            >
              <Pin className="size-3" />
              <span>{t.bandwidth.pinActiveHardware}</span>
            </button>
          </div>

          {/* Toggles: Direction, Nominal/Goodput, Unit */}
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={direction}
              onChange={setDirection}
              ariaLabel={`${t.bandwidth.unidirectional} / ${t.bandwidth.bidirectional}`}
              options={[
                { value: "uni", label: t.bandwidth.unidirectional },
                { value: "bi", label: t.bandwidth.bidirectional },
              ]}
            />
            <SegmentedControl
              value={mode}
              onChange={setMode}
              ariaLabel={`${t.bandwidth.nominal} / ${t.bandwidth.effective}`}
              options={[
                { value: "nominal", label: t.bandwidth.nominal },
                { value: "effective", label: t.bandwidth.effective },
              ]}
            />
            <SegmentedControl
              value={unit}
              onChange={setUnit}
              ariaLabel="GB/s / Gb/s"
              options={[
                { value: "GB/s", label: "GB/s" },
                { value: "Gbps", label: "Gb/s" },
              ]}
            />
          </div>
        </div>

        {/* Interactive Payload Transfer Input */}
        <div className="border-border flex flex-col gap-3 border-t pt-3.5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            <label
              htmlFor="bw-payload-input"
              className="text-muted-foreground inline-flex items-center gap-1.5 text-xs font-semibold uppercase"
            >
              <HardDrive className="text-accent size-3.5" />
              {t.bandwidth.payloadTitle}:
            </label>
            <div className="flex items-center gap-1">
              <NumericInput
                id="bw-payload-input"
                value={transferGb}
                onChange={onChangeTransferGb}
                min={0.001}
                max={100000}
                step={1}
                decimals={3}
                ariaLabel={t.bandwidth.payloadTitle}
                className="bg-background border-border text-foreground focus:border-accent w-28 rounded-md border px-2.5 py-1 text-right text-xs font-semibold"
              />
              <span className="text-muted-foreground text-xs font-medium">GB</span>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => onChangeTransferGb(Math.max(0.001, activeWeightsGb))}
              className="border-border bg-background text-muted-foreground hover:border-viz-orange hover:text-viz-orange rounded border px-2 py-1 text-[11px] font-medium tabular-nums transition-colors"
              title={activeModelName}
            >
              {t.bandwidth.payloadPresets.modelWeights} ({activeWeightsGb.toFixed(1)}{" "}
              GB)
            </button>
            <button
              type="button"
              onClick={() => onChangeTransferGb(Math.max(0.01, activeBatchKvGb))}
              className="border-border bg-background text-muted-foreground hover:border-viz-cyan hover:text-viz-cyan rounded border px-2 py-1 text-[11px] font-medium tabular-nums transition-colors"
            >
              {t.bandwidth.payloadPresets.batchKv} ({activeBatchKvGb.toFixed(2)} GB)
            </button>
            <button
              type="button"
              onClick={() => onChangeTransferGb(Math.max(0.001, activeSingleSeqKvGb))}
              className="border-border bg-background text-muted-foreground hover:border-viz-cyan hover:text-viz-cyan rounded border px-2 py-1 text-[11px] font-medium tabular-nums transition-colors"
            >
              {t.bandwidth.payloadPresets.singleSeqKv} ({activeSingleSeqKvGb.toFixed(2)}{" "}
              GB)
            </button>
            <button
              type="button"
              onClick={() => onChangeTransferGb(100)}
              className="border-border bg-background text-muted-foreground hover:border-accent hover:text-accent rounded border px-2 py-1 text-[11px] font-medium tabular-nums transition-colors"
            >
              {t.bandwidth.payloadPresets.ckpt100}
            </button>
            <button
              type="button"
              onClick={() => onChangeTransferGb(1000)}
              className="border-border bg-background text-muted-foreground hover:border-accent hover:text-accent rounded border px-2 py-1 text-[11px] font-medium tabular-nums transition-colors"
            >
              {t.bandwidth.payloadPresets.dataset1tb}
            </button>
          </div>
        </div>
      </div>

      {/* Log-Scale Ladder Table (with aligned decade ruler & mobile scroll wrapper) */}
      <div className="bg-surface border-border relative rounded-lg border">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-border bg-background/70 text-muted-foreground border-b text-[11px] uppercase">
                <th className="min-w-[230px] px-4 py-2.5 font-semibold">
                  {t.bandwidth.interconnectTierCol}
                </th>
                <th
                  className="min-w-[260px] px-4 py-2 font-semibold"
                  title={t.bandwidth.logRulerNote}
                >
                  <div className="flex items-baseline justify-between gap-2">
                    <span>{t.bandwidth.bwCol}</span>
                    <span className="text-muted-foreground/80 text-[9px] font-normal normal-case">
                      {unit === "Gbps" ? "b/s" : "GB/s"}
                    </span>
                  </div>
                  {/* Aligned Decade Ruler matching bar tick positions */}
                  <div
                    className="relative mt-1 h-3 w-full text-[9px] font-normal normal-case tabular-nums"
                    aria-label={t.bandwidth.logRulerNote}
                  >
                    {DECADE_MARKS.map(mark => (
                      <span
                        key={mark}
                        style={{ left: `${bwToLogPct(mark)}%` }}
                        className="text-muted-foreground/85 absolute top-0 -translate-x-1/2 whitespace-nowrap"
                      >
                        {formatDecadeTick(mark, unit)}
                      </span>
                    ))}
                  </div>
                </th>
                <th className="px-3 py-2.5 text-right font-semibold whitespace-nowrap">
                  {t.bandwidth.latencyCol}
                </th>
                <th className="px-4 py-2.5 text-right font-semibold whitespace-nowrap">
                  {t.bandwidth.oneWayTransferCol} ({formatBytesDecimal(payloadBytes, 1)}
                  )
                </th>
              </tr>
            </thead>
            <tbody className="divide-border/70 divide-y">
              {filteredEntries.map(entry => {
                const displayBw = getDisplayBandwidthGbs(entry, direction, mode);
                // One-way transfer time uses unidirectional stream speed + wire/TTFB startup latency
                const transferBw = getDisplayBandwidthGbs(entry, "uni", mode);
                const transferSec = calculateTransferSeconds(
                  payloadBytes,
                  transferBw,
                  entry.latencyNs
                );
                const barPct = bwToLogPct(displayBw);
                const styles = TIER_STYLES[entry.tier];
                const isActiveMatch = activeGpuEntryIds.has(entry.id);

                return (
                  <tr
                    key={entry.id}
                    className={`hover:bg-surface-hover/60 transition-colors ${
                      isActiveMatch ? "bg-accent-soft/20" : ""
                    }`}
                  >
                    <td className="px-4 py-2.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-foreground font-semibold">
                          {entry.name}
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] leading-none font-medium ${styles.badge}`}
                        >
                          {tierLabels[entry.tier]}
                        </span>
                        {isActiveMatch && (
                          <span className="border-accent/40 bg-accent-soft text-accent rounded border px-1.5 py-0.5 text-[9px] leading-none font-semibold">
                            {t.bandwidth.activeGpuHighlightBadge}
                          </span>
                        )}
                      </div>
                      <div className="text-muted-foreground mt-0.5 text-[11px]">
                        {entry.protocol} · {entry.scope}
                        {direction === "bi" && entry.duplexMode === "shared" && (
                          <span className="text-muted-foreground/75 ml-1.5 italic">
                            ({t.bandwidth.sharedNote})
                          </span>
                        )}
                      </div>
                    </td>

                    <td className="px-4 py-2.5">
                      <div className="mb-1 flex items-baseline justify-between gap-2">
                        <span className="text-foreground font-semibold whitespace-nowrap tabular-nums">
                          {formatBandwidthGbs(displayBw, unit)}
                        </span>
                        <span className="text-muted-foreground text-[10px] whitespace-nowrap tabular-nums">
                          {t.common.eff} {(entry.effectiveRatio * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="bg-background border-border/60 relative h-2.5 w-full overflow-hidden rounded-full border">
                        {DECADE_MARKS.map(mark => (
                          <span
                            key={mark}
                            style={{ left: `${bwToLogPct(mark)}%` }}
                            className="bg-border/60 pointer-events-none absolute top-0 bottom-0 w-px"
                          />
                        ))}
                        <div
                          className={`${styles.bar} h-full rounded-full transition-all duration-200`}
                          style={{ width: `${Math.max(2, barPct)}%` }}
                        />
                      </div>
                    </td>

                    <td className="text-muted-foreground px-3 py-2.5 text-right whitespace-nowrap tabular-nums">
                      {entry.latencyLabel}
                    </td>

                    <td className="text-foreground px-4 py-2.5 text-right font-semibold whitespace-nowrap tabular-nums">
                      {formatDurationSeconds(transferSec)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
