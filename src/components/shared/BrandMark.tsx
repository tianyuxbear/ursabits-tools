interface BrandMarkProps {
  className?: string;
}

export function BrandMark({ className = "size-6 shrink-0" }: BrandMarkProps) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect
        x="2"
        y="2"
        width="60"
        height="60"
        rx="14"
        fill="#212737"
        stroke="#343f60"
        strokeWidth="2"
      />
      <path
        d="M12 16 V50 H52"
        stroke="#343f60"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M13 48 L33 21 H52"
        stroke="#ff6b01"
        strokeWidth="3.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M33 25 V49"
        stroke="#ff6b01"
        strokeOpacity="0.35"
        strokeWidth="1.6"
        strokeDasharray="2.5 3"
      />
      <path
        d="M15 34 L22 33 L29 36 L36 39 L37 46 L48 45 L48 34 L36 39"
        stroke="#eaedf3"
        strokeOpacity="0.65"
        strokeWidth="1.9"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="15" cy="34" r="2.1" fill="#eaedf3" />
      <circle cx="22" cy="33" r="2.1" fill="#eaedf3" />
      <circle cx="29" cy="36" r="2.1" fill="#eaedf3" />
      <circle cx="36" cy="39" r="2.2" fill="#eaedf3" />
      <circle cx="37" cy="46" r="2.2" fill="#eaedf3" />
      <circle cx="48" cy="45" r="2.2" fill="#eaedf3" />
      <circle cx="48" cy="34" r="2.3" fill="#38bdf8" />
      <circle cx="33" cy="21" r="6.5" fill="#ff6b01" fillOpacity="0.22" />
      <circle cx="33" cy="21" r="3.6" fill="#ff6b01" />
    </svg>
  );
}
