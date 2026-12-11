import { useMemo } from "react";
import type { ModelSpec } from "../../data/models";
import { expectedUniqueExpertsHit } from "../../core/modelParams";
import { formatParams } from "../../core/format";
import type { Dictionary } from "../../i18n";

interface MoeSaturationChartProps {
  model: ModelSpec;
  batchSize: number;
  sharedParamsB: number;
  routedExpertPoolParamsB: number;
  expectedHitExperts: number;
  totalRoutedExperts: number;
  uniqueParamsReadAtBatchB: number;
  t: Dictionary;
}

const ALL_SAMPLE_BATCHES = [
  1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536,
  2048, 3072, 4096,
];

export function MoeSaturationChart({
  model,
  batchSize,
  sharedParamsB,
  routedExpertPoolParamsB,
  expectedHitExperts,
  totalRoutedExperts,
  uniqueParamsReadAtBatchB,
  t,
}: MoeSaturationChartProps) {
  const moeCurve = useMemo(() => {
    if (!model.isMoe || !model.totalExperts || !model.activeExperts) {
      return null;
    }
    const baseMaxB = Math.max(
      128,
      Math.min(512, Math.ceil((model.totalExperts / model.activeExperts) * 3.5))
    );
    const maxB =
      batchSize > baseMaxB
        ? Math.min(4096, Math.pow(2, Math.ceil(Math.log2(batchSize))))
        : baseMaxB;

    const samples = ALL_SAMPLE_BATCHES.filter(b => b <= maxB);
    if (!samples.includes(batchSize) && batchSize <= maxB) {
      samples.push(batchSize);
      samples.sort((a, b) => a - b);
    }

    const ceilingParamsB = Math.max(
      sharedParamsB + routedExpertPoolParamsB,
      model.activeParamsB,
      0.1
    );

    return {
      maxB,
      ceilingParamsB,
      points: samples.map(b => {
        const hit = expectedUniqueExpertsHit(
          model.totalExperts!,
          model.activeExperts!,
          b
        );
        const readB =
          sharedParamsB + (hit / model.totalExperts!) * routedExpertPoolParamsB;
        return { b, hit, readB };
      }),
    };
  }, [model, batchSize, sharedParamsB, routedExpertPoolParamsB]);

  if (!moeCurve) return null;

  const PLOT_LEFT = 48;
  const PLOT_RIGHT = 545;
  const PLOT_W = PLOT_RIGHT - PLOT_LEFT;
  const PLOT_BOTTOM = 116;
  const PLOT_H = 94;

  const toX = (b: number) =>
    PLOT_LEFT +
    (Math.log2(Math.max(1, Math.min(b, moeCurve.maxB))) /
      Math.log2(Math.max(2, moeCurve.maxB))) *
      PLOT_W;

  const toY = (paramsB: number) => {
    const frac = Math.min(1, Math.max(0, paramsB / moeCurve.ceilingParamsB));
    return PLOT_BOTTOM - frac * PLOT_H;
  };

  const activeX = toX(batchSize);
  const activeY = toY(uniqueParamsReadAtBatchB);
  const activeBaselineY = toY(model.activeParamsB);

  // Clean quadrant placement for a monotonically rising curve:
  // Top-left for x > 165, bottom-right near B=1 — with surface pill backdrop to prevent any collision
  const placeLeft = activeX > 165;
  const labelText = `B=${batchSize}: ${formatParams(uniqueParamsReadAtBatchB)}`;
  const pillW = Math.max(76, labelText.length * 6.6 + 12);
  const pillH = 18;
  const rawPillX = placeLeft ? activeX - 10 - pillW : activeX + 10;
  const pillX = Math.max(PLOT_LEFT + 2, Math.min(PLOT_RIGHT - pillW - 2, rawPillX));
  const rawPillY = placeLeft ? activeY - pillH - 6 : activeY + 8;
  const pillY = Math.max(4, Math.min(PLOT_BOTTOM - pillH - 2, rawPillY));

  const xTicks =
    moeCurve.maxB > 512
      ? [1, 4, 16, 64, 256, 1024, 4096].filter(b => b <= moeCurve.maxB)
      : [1, 4, 16, 64, 256, 512].filter(b => b <= moeCurve.maxB);

  return (
    <div className="bg-surface border-border rounded-lg border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-foreground text-xs font-semibold tracking-wide uppercase">
            {t.modelKv.moeSaturationTitle}
          </h2>
          <p className="text-muted-foreground mt-0.5 text-xs">
            {t.modelKv.moeSaturationDesc}
          </p>
        </div>
        <span className="text-viz-cyan text-xs font-semibold tabular-nums">
          E_hit(B={batchSize}) ≈ {expectedHitExperts.toFixed(1)} / {totalRoutedExperts}{" "}
          {t.modelKv.expertsUnit}
        </span>
      </div>

      <div className="mt-3">
        <svg
          viewBox="0 0 560 142"
          className="h-36 w-full overflow-visible"
          role="img"
          aria-label={t.modelKv.moeSaturationTitle}
        >
          {[0.25, 0.5, 0.75, 1].map(frac => {
            const y = PLOT_BOTTOM - frac * PLOT_H;
            return (
              <g key={frac}>
                <line
                  x1={PLOT_LEFT}
                  y1={y}
                  x2={PLOT_RIGHT}
                  y2={y}
                  stroke="var(--border)"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
                <text
                  x={PLOT_LEFT - 6}
                  y={y + 3.5}
                  textAnchor="end"
                  fill="var(--muted-foreground)"
                  fontSize={10}
                >
                  {formatParams(moeCurve.ceilingParamsB * frac)}
                </text>
              </g>
            );
          })}

          {/* Single-token active parameter baseline */}
          <line
            x1={PLOT_LEFT}
            y1={activeBaselineY}
            x2={PLOT_RIGHT}
            y2={activeBaselineY}
            stroke="var(--muted-foreground)"
            strokeDasharray="4 4"
            strokeWidth={1}
            opacity={0.55}
          />

          {/* Saturation curve */}
          <polyline
            fill="none"
            stroke="var(--viz-cyan)"
            strokeWidth={2.2}
            points={moeCurve.points
              .map(pt => `${toX(pt.b).toFixed(1)},${toY(pt.readB).toFixed(1)}`)
              .join(" ")}
          />

          {/* Active Batch Marker + Surface Pill Label (always --viz-orange against --viz-cyan) */}
          <g>
            <line
              x1={activeX}
              y1={activeY}
              x2={activeX}
              y2={PLOT_BOTTOM}
              stroke="var(--viz-orange)"
              strokeDasharray="2 2"
              strokeWidth={1.1}
            />
            <circle
              cx={activeX}
              cy={activeY}
              r={4.5}
              fill="var(--viz-orange)"
              stroke="var(--background)"
              strokeWidth={1.6}
            />
            <rect
              x={pillX}
              y={pillY}
              width={pillW}
              height={pillH}
              rx={4}
              fill="var(--surface)"
              fillOpacity={0.94}
              stroke="var(--border)"
              strokeWidth={0.9}
            />
            <text
              x={pillX + pillW / 2}
              y={pillY + 12.5}
              textAnchor="middle"
              fill="var(--viz-orange)"
              fontSize={10.5}
              fontWeight={600}
            >
              {labelText}
            </text>
          </g>

          {/* X-axis Batch Ticks */}
          {xTicks.map(b => (
            <text
              key={b}
              x={toX(b)}
              y={134}
              textAnchor="middle"
              fill="var(--muted-foreground)"
              fontSize={10}
            >
              B={b}
            </text>
          ))}
        </svg>
      </div>
    </div>
  );
}
