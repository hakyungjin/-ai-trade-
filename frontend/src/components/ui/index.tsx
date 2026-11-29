import { createContext, useCallback, useContext, useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import { Loader2 } from "lucide-react";
import type { Importance } from "@/types";

export function Card({ title, actions, children, className = "" }: {
  title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`min-w-0 rounded-xl border border-line bg-surface p-4 sm:p-5 ${className}`}>
      {(title || actions) && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          {title && <h2 className="text-[15px] font-semibold">{title}</h2>}
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

type Variant = "primary" | "secondary" | "ghost" | "danger";
const VARIANTS: Record<Variant, string> = {
  primary: "bg-accent text-white hover:brightness-110",
  secondary: "border border-line bg-surface hover:bg-surface-2",
  ghost: "hover:bg-surface-2 text-muted hover:text-ink",
  danger: "border border-line bg-surface text-crit hover:bg-surface-2",
};

export function Button({ variant = "secondary", loading, children, className = "", ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; loading?: boolean }) {
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={`inline-flex h-9 items-center justify-center gap-1.5 rounded-lg px-3 text-sm font-medium transition
        disabled:cursor-not-allowed disabled:opacity-50 ${VARIANTS[variant]} ${className}`}
    >
      {loading && <Loader2 className="size-4 animate-spin" />}
      {children}
    </button>
  );
}

export function Kpi({ label, value, valueClass = "", hint, unit }: {
  label: string; value: ReactNode; valueClass?: string; hint?: string; unit?: string;
}) {
  return (
    <div className="rounded-xl border border-line bg-surface px-4 py-3" title={hint}>
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-1 flex items-baseline gap-1">
        <span className={`text-xl font-semibold tracking-tight sm:text-2xl ${valueClass}`}>{value}</span>
        {unit && <span className="text-xs font-medium text-muted">{unit}</span>}
      </div>
    </div>
  );
}

/** 표 헤더 등에 붙이는 작은 단위 표시 */
export function Unit({ children = "USDT" }: { children?: ReactNode }) {
  return <span className="ml-0.5 text-[10px] font-normal opacity-70">{children}</span>;
}

export function Segmented<T extends string>({ value, options, onChange, size = "md" }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; size?: "sm" | "md";
}) {
  return (
    <div className="inline-flex rounded-lg border border-line bg-surface-2 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          onClick={() => onChange(o.value)}
          className={`rounded-md font-medium transition ${size === "sm" ? "px-2 py-1 text-xs" : "px-3 py-1.5 text-sm"}
            ${value === o.value ? "bg-surface text-ink shadow-sm" : "text-muted hover:text-ink"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Chip({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`rounded-full border px-2.5 py-1 text-xs font-medium transition ${
        active ? "border-accent bg-accent text-white" : "border-line text-muted hover:text-ink"}`}
    >
      {children}
    </button>
  );
}

const IMPORTANCE_STYLE: Record<Importance, string> = {
  상: "bg-crit/15 text-crit",
  중: "bg-warn/15 text-warn",
  하: "bg-surface-2 text-muted",
};
export function ImportanceBadge({ level }: { level: Importance }) {
  return <span className={`inline-block rounded px-1.5 py-0.5 text-xs font-semibold ${IMPORTANCE_STYLE[level]}`}>{level}</span>;
}

export function SideBadge({ side }: { side: "long" | "short" }) {
  return (
    <span className={`rounded px-1.5 py-0.5 text-xs font-semibold ${side === "long" ? "bg-up/15 text-up" : "bg-down/15 text-down"}`}>
      {side === "long" ? "롱" : "숏"}
    </span>
  );
}

export function Tag({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "accent" }) {
  return (
    <span className={`inline-block whitespace-nowrap rounded px-1.5 py-0.5 text-xs ${
      tone === "accent" ? "bg-accent/15 text-accent" : "bg-surface-2 text-muted"}`}>
      {children}
    </span>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-lg border border-dashed border-line px-4 py-8 text-center text-sm text-muted">{children}</div>;
}

export function ErrorBox({ children }: { children: ReactNode }) {
  return <div className="rounded-lg bg-crit/10 px-3 py-2 text-sm text-crit">{children}</div>;
}

// ---------- 토스트 ----------
type Toast = { id: number; kind: "ok" | "err"; text: string };
const ToastCtx = createContext<(kind: Toast["kind"], text: string) => void>(() => {});
export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const push = useCallback((kind: Toast["kind"], text: string) => {
    const id = Date.now() + Math.random();
    setItems((xs) => [...xs, { id, kind, text }]);
    setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), kind === "err" ? 7000 : 3500);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="pointer-events-none fixed inset-x-0 bottom-4 z-50 flex flex-col items-center gap-2 px-4">
        {items.map((t) => (
          <div key={t.id} role="status"
            className={`pointer-events-auto max-w-lg rounded-lg px-4 py-2.5 text-sm shadow-lg ${
              t.kind === "ok" ? "bg-ink text-bg" : "bg-crit text-white"}`}>
            {t.text}
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}
