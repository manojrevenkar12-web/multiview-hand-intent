import type { Results } from "../../shared/data";
import { f2 } from "../../shared/format";

/* Macro F1 per held-out person: the full design against one camera and against hand-tuned rules. */
export function People({ data }: { data: Results }) {
  const D = data.results.designs;
  const lead = D[data.lead]?.per_user_macro_f1 ?? {};
  const users = Object.keys(lead);
  if (!users.length) return <p className="lede">No per-person results in this file.</p>;
  const series = [
    { key: "monocular", cls: "dot-base" },
    { key: "full_rules", cls: "dot-mid" },
    { key: data.lead, cls: "dot-signal" },
  ];
  const W = 640, row = 26, H = users.length * row + 30, x0 = 90, x1 = W - 20;
  const lo = 0.3;
  const X = (v: number) => x0 + ((Math.max(v, lo) - lo) / (1 - lo)) * (x1 - x0);
  return (
    <svg className="people" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Macro F1 for each person: one camera, rules and the full design">
      {[0.4, 0.6, 0.8, 1].map((v) => (
        <g key={v}><line x1={X(v)} x2={X(v)} y1={4} y2={H - 22} className="grid" /><text x={X(v)} y={H - 6} className="tick">{v.toFixed(1)}</text></g>
      ))}
      {users.map((u, i) => {
        const y = 16 + i * row;
        const vals = series.map((s) => D[s.key]?.per_user_macro_f1[u] ?? 0);
        return (
          <g key={u}>
            <text x={0} y={y + 4} className="who">{u}</text>
            <line x1={X(Math.min(...vals))} x2={X(Math.max(...vals))} y1={y} y2={y} className="span" />
            {series.map((s, k) => <circle key={s.key} cx={X(vals[k] ?? 0)} cy={y} r={5} className={s.cls}><title>{`${data.short[s.key]}: ${f2(vals[k] ?? 0)}`}</title></circle>)}
          </g>
        );
      })}
    </svg>
  );
}
