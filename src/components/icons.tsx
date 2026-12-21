import type { SVGProps } from "react";

type P = SVGProps<SVGSVGElement>;
const base = (p: P) => ({
    width: p.width ?? 20,
    height: p.height ?? 20,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: p.strokeWidth ?? 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    ...p,
});

export const MicIcon = (p: P) => (
    <svg {...base(p)}>
        <rect x="9" y="2" width="6" height="12" rx="3" />
        <path d="M5 10a7 7 0 0 0 14 0" />
        <path d="M12 17v4" />
    </svg>
);

export const MusicIcon = (p: P) => (
    <svg {...base(p)}>
        <path d="M9 18V5l12-2v13" />
        <circle cx="6" cy="18" r="3" />
        <circle cx="18" cy="16" r="3" />
    </svg>
);

export const HomeIcon = (p: P) => (
    <svg {...base(p)}>
        <path d="M3 10.5 12 3l9 7.5" />
        <path d="M5 9.5V21h14V9.5" />
        <path d="M10 21v-6h4v6" />
    </svg>
);

export const UploadIcon = (p: P) => (
    <svg {...base(p)}>
        <path d="M12 3v12" />
        <path d="m7 8 5-5 5 5" />
        <path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
    </svg>
);

export const PlayIcon = (p: P) => (
    <svg {...base({ ...p, fill: "currentColor", strokeWidth: 0 })}>
        <path d="M8 5.5v13a1 1 0 0 0 1.53.85l10-6.5a1 1 0 0 0 0-1.7l-10-6.5A1 1 0 0 0 8 5.5z" />
    </svg>
);

export const PauseIcon = (p: P) => (
    <svg {...base({ ...p, fill: "currentColor", strokeWidth: 0 })}>
        <rect x="6" y="5" width="4" height="14" rx="1" />
        <rect x="14" y="5" width="4" height="14" rx="1" />
    </svg>
);

export const BackIcon = (p: P) => (
    <svg {...base(p)}>
        <path d="M19 12H5" />
        <path d="m11 18-6-6 6-6" />
    </svg>
);

export const TrashIcon = (p: P) => (
    <svg {...base(p)}>
        <path d="M3 6h18" />
        <path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2" />
        <path d="M6 6l1 14a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-14" />
    </svg>
);

export const CheckIcon = (p: P) => (
    <svg {...base(p)}>
        <path d="m4 12.5 5 5L20 6.5" />
    </svg>
);

export const SparkIcon = (p: P) => (
    <svg {...base(p)}>
        <path d="M12 2v5M12 17v5M2 12h5M17 12h5M4.9 4.9l3.5 3.5M15.6 15.6l3.5 3.5M19.1 4.9l-3.5 3.5M8.4 15.6l-3.5 3.5" />
    </svg>
);

export const TimerIcon = (p: P) => (
    <svg {...base(p)}>
        <circle cx="12" cy="13" r="8" />
        <path d="M12 9v4l2.5 2.5" />
        <path d="M9 2h6" />
    </svg>
);

export const UsersIcon = (p: P) => (
    <svg {...base(p)}>
        <circle cx="9" cy="8" r="3.5" />
        <path d="M2.5 20a6.5 6.5 0 0 1 13 0" />
        <path d="M16 5.5a3 3 0 0 1 0 5.8" />
        <path d="M17.5 14a6.5 6.5 0 0 1 4 6" />
    </svg>
);

export const SearchIcon = (p: P) => (
    <svg {...base(p)}>
        <circle cx="11" cy="11" r="7" />
        <path d="m21 21-4.3-4.3" />
    </svg>
);