import { useCallback, useRef, useState, type KeyboardEvent } from "react";

export interface NumericInputProps {
  id?: string;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step?: number | "any";
  integer?: boolean;
  decimals?: number;
  ariaLabel?: string;
  className?: string;
  placeholder?: string;
  disabled?: boolean;
}

export function NumericInput({
  id,
  value,
  onChange,
  min,
  max,
  step,
  integer = false,
  decimals,
  ariaLabel,
  className = "",
  placeholder,
  disabled = false,
}: NumericInputProps) {
  const formatValue = useCallback(
    (v: number): string => {
      if (!Number.isFinite(v)) return String(min);
      if (integer) return String(Math.round(v));
      if (decimals !== undefined) return String(Number(v.toFixed(decimals)));
      return String(v);
    },
    [integer, decimals, min]
  );

  const normalize = useCallback(
    (raw: number): number => {
      let next = Math.min(max, Math.max(min, raw));
      if (integer) {
        next = Math.min(max, Math.max(min, Math.round(next)));
      } else if (decimals !== undefined) {
        next = Number(next.toFixed(decimals));
      }
      return next;
    },
    [min, max, integer, decimals]
  );

  const [focused, setFocused] = useState(false);
  const [draft, setDraft] = useState(() => formatValue(value));
  const skipBlurCommitRef = useRef(false);
  const initialValueRef = useRef(value);

  const commit = useCallback(
    (rawText: string) => {
      const trimmed = rawText.trim();
      const parsed = trimmed === "" ? Number.NaN : Number(trimmed);
      if (!Number.isFinite(parsed)) {
        setDraft(formatValue(value));
        return;
      }
      const next = normalize(parsed);
      if (next !== value) {
        onChange(next);
      }
      setDraft(formatValue(next));
    },
    [formatValue, normalize, onChange, value]
  );

  const handleFocus = () => {
    skipBlurCommitRef.current = false;
    initialValueRef.current = value;
    setDraft(formatValue(value));
    setFocused(true);
  };

  const handleBlur = () => {
    if (skipBlurCommitRef.current) {
      skipBlurCommitRef.current = false;
      setFocused(false);
      return;
    }
    commit(draft);
    setFocused(false);
  };

  const handleChange = (raw: string) => {
    setDraft(raw);
    const trimmed = raw.trim();
    if (trimmed === "" || trimmed.endsWith(".") || trimmed.endsWith("-")) {
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed) || parsed < min || parsed > max) {
      return;
    }
    if (integer && !Number.isInteger(parsed)) {
      return;
    }
    const next = normalize(parsed);
    if (next !== value) {
      onChange(next);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commit(draft);
      skipBlurCommitRef.current = true;
      e.currentTarget.blur();
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      const restored = initialValueRef.current;
      if (restored !== value) {
        onChange(restored);
      }
      setDraft(formatValue(restored));
      setFocused(false);
      skipBlurCommitRef.current = true;
      e.currentTarget.blur();
      return;
    }
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const delta =
        typeof step === "number" && Number.isFinite(step) && step > 0
          ? step
          : integer
            ? 1
            : 0.1;
      const trimmed = draft.trim();
      const parsed = trimmed === "" ? Number.NaN : Number(trimmed);
      const base = Number.isFinite(parsed) ? parsed : value;
      const next = normalize(base + (e.key === "ArrowUp" ? delta : -delta));
      if (next !== value) {
        onChange(next);
      }
      setDraft(formatValue(next));
    }
  };

  return (
    <input
      id={id}
      type="text"
      inputMode={integer ? "numeric" : "decimal"}
      autoComplete="off"
      spellCheck={false}
      disabled={disabled}
      aria-label={ariaLabel}
      placeholder={placeholder}
      value={focused ? draft : formatValue(value)}
      onFocus={handleFocus}
      onBlur={handleBlur}
      onChange={e => handleChange(e.target.value)}
      onKeyDown={handleKeyDown}
      className={`tabular-nums ${className}`}
    />
  );
}
