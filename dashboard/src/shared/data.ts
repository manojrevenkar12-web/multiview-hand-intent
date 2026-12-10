import { useCallback, useEffect, useState } from "react";

/* Shapes of dashboard/public/data/results.json as `mhi export` writes it. Only the fields the dashboard shows. */
export interface PerClass { f1: number; precision: number; recall: number; true: number }
export interface Design {
  macro_f1: number; per_class: Record<string, PerClass>; false_per_min: number; false_pinch_per_min: number;
  near_pinch_triggered: number; pinch_latency_ms: number | null; latency_ms: number | null;
  per_user_macro_f1: Record<string, number>;
  mpjpe_mm?: number; p95_mm?: number; availability?: number; tip_jitter_mm?: number;
}
export interface Claim { id: string; text: string; holds: boolean }
export type Point = [number, number] | [null, null];
export interface Replay {
  fps: number; truth: Point[][]; tracked: Point[][]; probs: number[][]; labels: number[]; events: [number, number, number][];
}
export interface Results {
  split: string; order: string[]; short: Record<string, string>; labels: Record<string, string>; notes: Record<string, string>; lead: string;
  results: {
    seed: number; users: number; sessions: number; minutes: number; gestures: Record<string, number>;
    designs: Record<string, Design>;
    compare: Record<string, { macro_f1_gain: number; users_better: number; users: number }>;
  };
  claims: { held: number; total: number; claims: Claim[] } | null;
  bench: { us_per_frame_median: number; cameras: number } | null;
  replay: Replay;
}

export const GESTURES = ["none", "pinch", "tap", "grab", "swipe"] as const;

export type Load<T> = { state: "loading" } | { state: "error"; message: string } | { state: "empty" } | { state: "ready"; data: T };

export function useJson<T>(path: string, isEmpty: (d: T) => boolean = () => false): Load<T> & { retry: () => void } {
  const [load, setLoad] = useState<Load<T>>({ state: "loading" });
  const [attempt, setAttempt] = useState(0);
  const retry = useCallback(() => setAttempt((a) => a + 1), []);
  useEffect(() => {
    let live = true;
    setLoad({ state: "loading" });
    fetch(path)
      .then(async (r) => {
        if (r.status === 404) { if (live) setLoad({ state: "empty" }); return; }
        if (!r.ok) throw new Error(`${path} answered HTTP ${r.status}`);
        const data = (await r.json()) as T;
        if (live) setLoad(isEmpty(data) ? { state: "empty" } : { state: "ready", data });
      })
      .catch((e: Error) => { if (live) setLoad({ state: "error", message: e.message }); });
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, attempt]);
  return { ...load, retry } as Load<T> & { retry: () => void };
}
