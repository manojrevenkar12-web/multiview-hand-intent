import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import type { Results } from "../../shared/data";
import { f2, ms, pct } from "../../shared/format";
import { Bar } from "../../shared/ui";
import "./designs.css";

export function Designs({ data }: { data: Results }) {
  const D = data.results.designs;
  const [open, setOpen] = useState<string | null>(data.lead);
  const maxFalse = Math.max(...data.order.map((k) => D[k]?.false_per_min ?? 0));
  return (
    <div className="designs" role="list">
      <div className="designs-head" aria-hidden="true">
        <span>Design</span><span>Macro F1</span><span>False gestures a minute</span><span>Near-pinches that fired</span><span>Pinch latency</span>
      </div>
      {data.order.map((k) => {
        const d = D[k];
        if (!d) return null;
        const lead = k === data.lead;
        return (
          <div key={k} role="listitem" className={`design ${lead ? "design-lead" : ""}`}>
            <button className="design-row" aria-expanded={open === k} onClick={() => setOpen(open === k ? null : k)}>
              <span className="design-name">{data.labels[k]}</span>
              <span className="cell"><Bar value={d.macro_f1} max={1} tone={lead ? "signal" : undefined} label={`${data.short[k]} macro F1 ${f2(d.macro_f1)}`} /><b className="num">{f2(d.macro_f1)}</b></span>
              <span className="cell"><Bar value={d.false_per_min} max={maxFalse} tone="alert" label={`${data.short[k]} ${f2(d.false_per_min)} false gestures a minute`} /><b className="num">{f2(d.false_per_min)}</b></span>
              <span className="num">{pct(d.near_pinch_triggered)}</span>
              <span className="num">{ms(d.pinch_latency_ms)}</span>
            </button>
            <AnimatePresence initial={false}>
              {open === k && (
                <motion.div className="design-note" initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }}
                  transition={{ duration: 0.22, ease: [0.2, 0, 0, 1] }}>
                  <p>{data.notes[k]}</p>
                  <p className="per-class">{Object.entries(d.per_class).map(([g, c]) => <span key={g}>{g} <b className="num">{f2(c.f1)}</b></span>)}</p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        );
      })}
    </div>
  );
}
