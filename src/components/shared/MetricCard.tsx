import type { ReactNode } from "react";

interface MetricCardProps {
  label: string;
  value: string;
  sublabel?: string;
  badge?: ReactNode;
  accentColor?: "orange" | "cyan" | "emerald" | "violet" | "rose" | "neutral";
  footer?: ReactNode;
}

const ACCENT_BORDER: Record<NonNullable<MetricCardProps["accentColor"]>, string> = {
  orange: "border-t-viz-orange",
  cyan: "border-t-viz-cyan",
  emerald: "border-t-viz-emerald",
  violet: "border-t-viz-violet",
  rose: "border-t-viz-rose",
  neutral: "border-t-border",
};

export function MetricCard({
  label,
  value,
  sublabel,
  badge,
  accentColor = "neutral",
  footer,
}: MetricCardProps) {
  return (
    <div
      className={`bg-surface border-border flex min-w-0 flex-col justify-between rounded-lg border border-t-2 p-4 ${ACCENT_BORDER[accentColor]}`}
    >
      <div className="min-w-0">
        <div className="flex items-start justify-between gap-2">
          <span className="text-muted-foreground text-xs font-medium tracking-wide uppercase">
            {label}
          </span>
          {badge}
        </div>
        <div className="text-foreground mt-2 text-2xl font-semibold tracking-tight tabular-nums">
          {value}
        </div>
        {sublabel && (
          <p className="text-muted-foreground mt-1 text-xs leading-relaxed tabular-nums">
            {sublabel}
          </p>
        )}
      </div>
      {footer && (
        <div className="border-border/70 mt-3 border-t pt-2.5 text-xs">{footer}</div>
      )}
    </div>
  );
}
