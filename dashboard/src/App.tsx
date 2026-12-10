import type { Results } from "./shared/data";
import { useJson } from "./shared/data";
import { f2, ms } from "./shared/format";
import { EmptyState, ErrorState, Section, Skeleton } from "./shared/ui";
import { Replay } from "./features/replay/Replay";
import { Designs } from "./features/designs/Designs";
import { Tracking } from "./features/tracking/Tracking";
import { People } from "./features/people/People";
import { Claims } from "./features/claims/Claims";
import "./app.css";

function Body({ data }: { data: Results }) {
  const r = data.results;
  const L = r.designs[data.lead];
  const M = r.designs["monocular"];
  const split = data.split === "heldout" ? "held-out" : "dev";
  const gestures = Object.values(r.gestures).reduce((a, b) => a + b, 0);
  return (
    <>
      <p className="summary">
        On {r.users} {split} people the system never trained on, the full tracker recognises {gestures} gestures with macro F1{" "}
        <b className="num">{L ? f2(L.macro_f1) : "–"}</b> against <b className="num">{M ? f2(M.macro_f1) : "–"}</b> for one camera, with{" "}
        <b className="num">{L ? f2(L.false_per_min) : "–"}</b> false gestures a minute and a pinch recognised {L ? ms(L.pinch_latency_ms) : "–"} after contact
        {data.bench ? <>, in <b className="num">{Math.round(data.bench.us_per_frame_median)} µs</b> a frame for {data.bench.cameras} cameras</> : null}.
      </p>
      <Replay data={data.replay} />
      <Section title="Six designs on the same hands" lede="Every design meets the same people, lighting, occlusions and detector mistakes. Select a design to see what it is and its F1 per gesture.">
        <Designs data={data} />
      </Section>
      <Section title="How good is the 3D hand" lede="Error against the true joints in frames where at least two cameras see the hand; jitter is the frame-to-frame wobble of the index fingertip.">
        <Tracking data={data} />
      </Section>
      <Section title="Person by person" lede="Macro F1 for each person: one camera, hand-tuned rules and the full design.">
        <People data={data} />
        <p className="key"><i className="dot-base" /> one camera <i className="dot-mid" /> rules <i className="dot-signal" /> full design</p>
      </Section>
      <Section title={data.claims ? `Claims written before the held-out run: ${data.claims.held} of ${data.claims.total} held` : "Claims"} lede="Locked by hash in results/heldout.lock before the held-out people ran once.">
        <Claims data={data} />
      </Section>
    </>
  );
}

export function App() {
  const load = useJson<Results>("./data/results.json", (d) => !d.results || Object.keys(d.results.designs ?? {}).length === 0);
  return (
    <div className="app">
      <header className="masthead">
        <h1>Pinch, tap, grab, swipe: from four cameras to one click</h1>
        <p>Multi-camera hand tracking and gesture recognition for a headset, measured stage by stage.</p>
      </header>
      <main>
        {load.state === "loading" && <Skeleton label="Loading the study results" />}
        {load.state === "error" && <ErrorState message={load.message} onRetry={load.retry} />}
        {load.state === "empty" && <EmptyState title="No results yet">Run <code>mhi dev</code> and <code>mhi export</code> to write <code>public/data/results.json</code>.</EmptyState>}
        {load.state === "ready" && <Body data={load.data} />}
      </main>
      <footer className="foot">Simulated headset world; the tracker, classifier and event detector are the real C++ core. Source: github.com/manojrevenkar12-web/multiview-hand-intent</footer>
    </div>
  );
}
