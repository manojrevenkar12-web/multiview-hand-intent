import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Point, Replay as ReplayData } from "../../shared/data";
import { GESTURES } from "../../shared/data";
import "./replay.css";

const PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];

function bounds(frames: Point[][]) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const f of frames) for (const [x, y] of f) {
    if (x === null || y === null) continue;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const pad = 18;
  return { x: x0 - pad, y: y0 - pad, w: x1 - x0 + 2 * pad, h: y1 - y0 + 2 * pad };
}

function Hand({ joints, className }: { joints: Point[]; className: string }) {
  return (
    <g className={className}>
      {joints.map(([x, y], j) => {
        const p = PARENT[j] ?? -1;
        const q = p >= 0 ? joints[p] : undefined;
        if (x === null || y === null || !q || q[0] === null || q[1] === null) return null;
        return <line key={j} x1={q[0]} y1={q[1]} x2={x} y2={y} />;
      })}
      {joints.map(([x, y], j) => (x === null || y === null ? null : <circle key={`j${j}`} cx={x} cy={y} r={j % 4 === 0 && j > 0 ? 3.2 : 2.4} />))}
    </g>
  );
}

export function Replay({ data }: { data: ReplayData }) {
  const reduce = useReducedMotion();
  const n = data.truth.length;
  const pinchFrame = Math.max(0, data.labels.indexOf(1));
  const [frame, setFrame] = useState(reduce ? pinchFrame : 0);
  const [playing, setPlaying] = useState(!reduce);
  const last = useRef<number | null>(null);
  const box = useMemo(() => bounds(data.truth), [data.truth]);

  useEffect(() => {
    if (!playing) { last.current = null; return; }
    let raf = 0;
    const tick = (t: number) => {
      if (last.current === null) last.current = t;
      const steps = Math.floor(((t - last.current) / 1000) * data.fps);
      if (steps > 0) {
        last.current += (steps * 1000) / data.fps;
        setFrame((f) => (f + steps) % n);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, data.fps, n]);

  const probs = data.probs[frame] ?? [1, 0, 0, 0, 0];
  const active = data.events.find(([, a, b]) => frame >= a && frame < b);
  const truthCls = data.labels[frame] ?? 0;
  const W = 640, H = 120;
  const X = (i: number) => (i / (n - 1)) * W;
  const line = (c: number) => data.probs.map((p, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${(H - 8 - (p[c] ?? 0) * (H - 28)).toFixed(1)}`).join(" ");

  return (
    <motion.div className="replay" initial={reduce ? false : { opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4, ease: [0.2, 0, 0, 1] }}>
      <div className="replay-stage">
        <svg viewBox={`${box.x} ${box.y} ${box.w} ${box.h}`} role="img" aria-label="A right hand seen from the wearer's eyes: the true hand in grey, the tracked hand in teal">
          <Hand joints={data.truth[frame] ?? []} className="hand-truth" />
          <Hand joints={data.tracked[frame] ?? []} className="hand-tracked" />
        </svg>
        <dl className="readout">
          <div><dt>Time</dt><dd className="num">{(frame / data.fps).toFixed(2)} s</dd></div>
          <div><dt>What the hand is doing</dt><dd>{truthCls ? GESTURES[truthCls] : "nothing in particular"}</dd></div>
          <div><dt>Pinch probability</dt><dd className="num">{(probs[1] ?? 0).toFixed(2)}</dd></div>
          <div className={active ? "fired" : ""}><dt>Event</dt><dd>{active ? `${GESTURES[active[0]]} detected` : "none"}</dd></div>
        </dl>
      </div>
      <svg className="timeline" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Class probabilities over four seconds, true gestures as bands, detected events as marks">
        {data.labels.map((c, i) => (c ? <rect key={i} x={X(i)} y={0} width={W / n + 0.5} height={10} className="truth-band" /> : null))}
        {[2, 3, 4].map((c) => <path key={c} d={line(c)} className="prob-other" />)}
        <path d={line(1)} className="prob-pinch" />
        {data.events.map(([c, a, b]) => <rect key={`${a}-${c}`} x={X(a)} y={H - 6} width={Math.max(2, X(b) - X(a))} height={6} className="event-mark" />)}
        <line x1={X(frame)} x2={X(frame)} y1={0} y2={H} className="playhead" />
      </svg>
      <div className="controls">
        <button className="button" onClick={() => setPlaying((p) => !p)}>{playing ? "Pause" : "Play"}</button>
        <label className="scrub">
          <span className="visually-hidden">Frame</span>
          <input type="range" min={0} max={n - 1} value={frame} onChange={(e) => { setPlaying(false); setFrame(Number(e.target.value)); }} />
        </label>
        <span className="legend"><i className="k-truth" /> true hand <i className="k-tracked" /> tracked <i className="k-pinch" /> pinch probability <i className="k-event" /> detected</span>
      </div>
    </motion.div>
  );
}
