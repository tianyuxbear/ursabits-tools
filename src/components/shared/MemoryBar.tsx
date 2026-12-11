import { formatBytesBinary } from "../../core/format";

interface MemorySegment {
  label: string;
  bytes: number;
  colorClass: string;
  dotClass: string;
}

interface MemoryBarProps {
  capacityBytes: number;
  segments: MemorySegment[];
  freeLabel: string;
  title: string;
  exceedsHbmTitle?: string;
}

export function MemoryBar({
  capacityBytes,
  segments,
  freeLabel,
  title,
  exceedsHbmTitle = "Exceeds HBM Capacity",
}: MemoryBarProps) {
  const safeCapacity =
    Number.isFinite(capacityBytes) && capacityBytes > 0 ? capacityBytes : 1;
  const totalUsed = segments.reduce(
    (sum, s) => sum + (Number.isFinite(s.bytes) && s.bytes > 0 ? s.bytes : 0),
    0
  );
  const isOom = totalUsed > safeCapacity;
  const denom = Math.max(safeCapacity, totalUsed, 1);
  const freeBytes = Math.max(0, safeCapacity - totalUsed);
  const usedPct = (totalUsed / safeCapacity) * 100;
  const limitPct = Math.min(100, Math.max(0, (safeCapacity / denom) * 100));

  return (
    <div className="bg-surface border-border rounded-lg border p-4">
      <div className="mb-2.5 flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-foreground text-xs font-semibold tracking-wide uppercase">
          {title}
        </span>
        <span
          className={`text-xs font-semibold tabular-nums ${
            isOom ? "text-viz-rose" : "text-muted-foreground"
          }`}
        >
          {formatBytesBinary(totalUsed)} / {formatBytesBinary(safeCapacity)} (
          {Number.isFinite(usedPct) ? `${usedPct.toFixed(1)}%` : "—"})
        </span>
      </div>

      {isOom && (
        <div className="relative mb-1 h-4 w-full">
          <span
            style={{
              left: `clamp(2.75rem, ${limitPct.toFixed(2)}%, calc(100% - 2.75rem))`,
            }}
            className="bg-viz-rose/15 text-viz-rose border-viz-rose/40 absolute top-0 -translate-x-1/2 rounded border px-1.5 py-0.5 text-[10px] leading-none font-semibold whitespace-nowrap tabular-nums"
          >
            100% HBM
          </span>
        </div>
      )}

      <div
        role="progressbar"
        aria-label={title}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(Math.min(9999, Math.max(0, usedPct)))}
        className="bg-background border-border relative flex h-4 w-full overflow-hidden rounded-full border"
      >
        {segments.map(seg => {
          const safeBytes = Number.isFinite(seg.bytes) && seg.bytes > 0 ? seg.bytes : 0;
          const pct = (safeBytes / denom) * 100;
          if (pct <= 0) return null;
          return (
            <div
              key={seg.label}
              style={{ width: `${Math.min(100, pct)}%` }}
              className={`${seg.colorClass} h-full transition-all duration-200`}
              title={`${seg.label}: ${formatBytesBinary(safeBytes)}`}
            />
          );
        })}
        {isOom && (
          <>
            <div
              style={{ left: `${limitPct}%` }}
              className="bg-oom-stripes bg-viz-rose/10 pointer-events-none absolute top-0 right-0 bottom-0"
              title={exceedsHbmTitle}
            />
            <div
              style={{ left: `${limitPct}%` }}
              className="bg-foreground pointer-events-none absolute top-0 bottom-0 w-0.5 shadow-xs"
              title="100% HBM Capacity Limit"
            />
          </>
        )}
      </div>

      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 text-xs">
        {segments.map(seg => (
          <div key={seg.label} className="flex items-center gap-1.5">
            <span className={`inline-block size-2.5 rounded-xs ${seg.dotClass}`} />
            <span className="text-muted-foreground">{seg.label}:</span>
            <span className="text-foreground font-medium tabular-nums">
              {formatBytesBinary(seg.bytes)}
            </span>
          </div>
        ))}
        {!isOom && (
          <div className="flex items-center gap-1.5">
            <span className="bg-muted inline-block size-2.5 rounded-xs" />
            <span className="text-muted-foreground">{freeLabel}:</span>
            <span className="text-viz-emerald font-medium tabular-nums">
              {formatBytesBinary(freeBytes)}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
