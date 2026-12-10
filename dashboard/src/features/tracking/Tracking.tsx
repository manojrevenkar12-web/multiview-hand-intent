import type { Results } from "../../shared/data";
import { f1, pct } from "../../shared/format";
import { Bar } from "../../shared/ui";

const METRICS = [
  { key: "mpjpe_mm", label: "Mean joint error", fmt: (v: number) => `${f1(v)} mm`, lower: true },
  { key: "p95_mm", label: "95th percentile", fmt: (v: number) => `${f1(v)} mm`, lower: true },
  { key: "availability", label: "Frames with a complete hand", fmt: (v: number) => pct(v), lower: false },
  { key: "tip_jitter_mm", label: "Fingertip jitter", fmt: (v: number) => `${f1(v)} mm`, lower: true },
] as const;

export function Tracking({ data }: { data: Results }) {
  const D = data.results.designs;
  const keys = data.order.filter((k) => D[k]?.mpjpe_mm !== undefined && k !== "full_rules");
  return (
    <div className="metric-grid">
      {METRICS.map((m) => {
        const vals = keys.map((k) => D[k]?.[m.key] ?? 0);
        const max = Math.max(...vals) * 1.05;
        return (
          <figure key={m.key} className="metric">
            <figcaption>{m.label}<span>{m.lower ? "lower is better" : "higher is better"}</span></figcaption>
            {keys.map((k, i) => (
              <div key={k} className="metric-row">
                <span className={k === data.lead ? "lead" : ""}>{data.short[k]}</span>
                <Bar value={vals[i] ?? 0} max={max} tone={k === data.lead ? "signal" : undefined} label={`${data.short[k]} ${m.label} ${m.fmt(vals[i] ?? 0)}`} />
                <b className="num">{m.fmt(vals[i] ?? 0)}</b>
              </div>
            ))}
          </figure>
        );
      })}
    </div>
  );
}
