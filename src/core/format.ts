export const GIB = 1024 ** 3;
export const MIB = 1024 ** 2;

export function formatBytesBinary(bytes: number, decimals = 2): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
  let idx = 0;
  let value = bytes;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx++;
  }
  const fixed = value >= 100 ? Math.min(decimals, 1) : decimals;
  return `${value.toFixed(fixed)} ${units[idx]}`;
}

export function formatBytesDecimal(bytes: number, decimals = 2): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let idx = 0;
  let value = bytes;
  while (value >= 1000 && idx < units.length - 1) {
    value /= 1000;
    idx++;
  }
  const fixed = value >= 100 ? Math.min(decimals, 1) : decimals;
  return `${value.toFixed(fixed)} ${units[idx]}`;
}

export function formatParams(paramsBillions: number): string {
  if (!Number.isFinite(paramsBillions) || paramsBillions <= 0) return "0 B";
  if (paramsBillions >= 1000) {
    return `${(paramsBillions / 1000).toFixed(2)}T`;
  }
  if (paramsBillions >= 100) {
    return `${paramsBillions.toFixed(0)}B`;
  }
  if (paramsBillions >= 10) {
    return `${paramsBillions.toFixed(1)}B`;
  }
  return `${paramsBillions.toFixed(2)}B`;
}

export function formatFlops(flops: number): string {
  if (!Number.isFinite(flops) || flops <= 0) return "0 FLOPs";
  const units = ["FLOPs", "KFLOPs", "MFLOPs", "GFLOPs", "TFLOPs", "PFLOPs", "EFLOPs"];
  let idx = 0;
  let value = flops;
  while (value >= 1000 && idx < units.length - 1) {
    value /= 1000;
    idx++;
  }
  const fixed = value >= 100 ? 1 : 2;
  return `${value.toFixed(fixed)} ${units[idx]}`;
}

/**
 * Format a compute rate given in TFLOPS cleanly across GF / TF / PF / EF.
 * When `compact` is true, returns axis-friendly labels such as "100T", "1P", "10E".
 */
export function formatFlopsRate(tflops: number, compact = false): string {
  if (!Number.isFinite(tflops) || tflops <= 0) return compact ? "0T" : "0 TF";

  let value: number;
  let unit: string;
  if (tflops >= 1_000_000) {
    value = tflops / 1_000_000;
    unit = compact ? "E" : "EF";
  } else if (tflops >= 1_000) {
    value = tflops / 1_000;
    unit = compact ? "P" : "PF";
  } else if (tflops >= 1) {
    value = tflops;
    unit = compact ? "T" : "TF";
  } else {
    value = tflops * 1_000;
    unit = compact ? "G" : "GF";
  }

  if (compact) {
    const isNearInt = Math.abs(value - Math.round(value)) < 1e-6;
    const formatted = isNearInt ? String(Math.round(value)) : value.toFixed(1);
    return `${formatted}${unit}`;
  }

  const fixed = value >= 100 ? 0 : value >= 10 ? 1 : 2;
  return `${value.toFixed(fixed)} ${unit}`;
}

export function formatBandwidthGbs(
  gbs: number,
  unit: "GB/s" | "Gbps" = "GB/s"
): string {
  if (!Number.isFinite(gbs) || gbs <= 0) return "—";
  if (unit === "Gbps") {
    const gbps = gbs * 8;
    if (gbps >= 1000) return `${(gbps / 1000).toFixed(2)} Tb/s`;
    return `${gbps >= 100 ? gbps.toFixed(0) : gbps.toFixed(1)} Gb/s`;
  }
  if (gbs >= 1000) {
    return `${(gbs / 1000).toFixed(2)} TB/s`;
  }
  if (gbs >= 100) return `${gbs.toFixed(0)} GB/s`;
  if (gbs >= 10) return `${gbs.toFixed(1)} GB/s`;
  return `${gbs.toFixed(2)} GB/s`;
}

export function formatDurationSeconds(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "0 s";
  if (seconds < 1e-6) return `${(seconds * 1e9).toFixed(1)} ns`;
  if (seconds < 1e-3) return `${(seconds * 1e6).toFixed(1)} μs`;
  if (seconds < 1) return `${(seconds * 1e3).toFixed(2)} ms`;
  if (seconds < 60) return `${seconds.toFixed(2)} s`;
  if (seconds < 3600) {
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return `${m}m ${s.toFixed(1)}s`;
  }
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return `${h}h ${m}m`;
}

export function formatCount(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return "0";
  const rounded = Math.round(n);
  if (rounded >= 999_995_000) return `${(rounded / 1_000_000_000).toFixed(2)}B`;
  if (rounded >= 999_950) return `${(rounded / 1_000_000).toFixed(2)}M`;
  if (rounded >= 10_000) return `${(rounded / 1_000).toFixed(1)}K`;
  return rounded.toLocaleString("en-US");
}

/**
 * Format arithmetic intensity (Ops/Byte) cleanly across <10, integers, k, and M.
 * Avoids awkward labels like "51229k" at 10M context (renders "51.2M").
 */
export function formatAi(ai: number): string {
  if (!Number.isFinite(ai) || ai <= 0) return "0.0";
  if (ai >= 999_500) {
    const m = ai / 1_000_000;
    return m >= 100 ? `${m.toFixed(0)}M` : `${m.toFixed(1)}M`;
  }
  if (ai >= 999.5) {
    const k = ai / 1_000;
    return k >= 100 ? `${k.toFixed(0)}k` : `${k.toFixed(1)}k`;
  }
  if (ai >= 10) return String(Math.round(ai));
  return ai.toFixed(1);
}
