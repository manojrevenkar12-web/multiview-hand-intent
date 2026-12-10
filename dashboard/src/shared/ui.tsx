import type { ReactNode } from "react";
import "./ui.css";

export function Skeleton({ rows = 5, label }: { rows?: number; label: string }) {
  return (
    <div className="skeleton" role="status" aria-label={label}>
      <div className="skeleton-block" />
      {Array.from({ length: rows }, (_, i) => <div key={i} className="skeleton-row" style={{ width: `${90 - i * 10}%` }} />)}
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div className="state state-error" role="alert">
      <p className="state-title">The study results could not be loaded</p>
      <p className="state-body">{message}. Run <code>mhi export</code> to write <code>public/data/results.json</code>, then try again.</p>
      <button className="button" onClick={onRetry}>Try again</button>
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="state">
      <p className="state-title">{title}</p>
      <p className="state-body">{children}</p>
    </div>
  );
}

export function Section({ title, lede, children }: { title: string; lede?: ReactNode; children: ReactNode }) {
  return (
    <section className="section" aria-label={title}>
      <h2>{title}</h2>
      {lede && <p className="lede">{lede}</p>}
      {children}
    </section>
  );
}

export function Bar({ value, max, tone, label }: { value: number; max: number; tone?: "signal" | "alert"; label: string }) {
  return (
    <div className="bar-track">
      <div role="img" aria-label={label} className={`bar ${tone ? `bar-${tone}` : ""}`} style={{ width: `${Math.max(0.5, (100 * Math.max(value, 0)) / max)}%` }} />
    </div>
  );
}
