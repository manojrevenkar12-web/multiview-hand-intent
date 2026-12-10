import type { Results } from "../../shared/data";

export function Claims({ data }: { data: Results }) {
  if (!data.claims) return <p className="lede">Claims have not been evaluated on this split yet. Run <code>mhi claims</code>.</p>;
  return (
    <ul className="claims">
      {data.claims.claims.map((c) => (
        <li key={c.id} className={c.holds ? "holds" : "fails"}>
          <span className="verdict">{c.holds ? "Held" : "Failed"}</span>
          <span>{c.text}</span>
        </li>
      ))}
    </ul>
  );
}
