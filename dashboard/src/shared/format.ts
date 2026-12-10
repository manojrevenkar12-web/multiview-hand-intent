export const f2 = (v: number) => v.toFixed(2);
export const f1 = (v: number) => v.toFixed(1);
export const pct = (v: number, d = 0) => `${(100 * v).toFixed(d)}%`;
export const ms = (v: number | null) => (v === null ? "–" : `${Math.round(v)} ms`);
