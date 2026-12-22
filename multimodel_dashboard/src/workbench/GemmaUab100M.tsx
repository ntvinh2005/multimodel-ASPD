import { lazy, Suspense, useState } from "react";
import audit from "./data/gemma4Uab100M.json";
import { ResearchNotesEditor } from "./ResearchNotesView";
import type { MatrixType } from "./types";
import "./gemmaUab100M.css";

const GemmaUab100MMotif = lazy(() => import("./GemmaUab100MMotif"));

type Page = "Component Explorer" | "Shared Subgraph Discovery" | "Cross-model Graph Comparison";
const pages: Page[] = ["Component Explorer", "Shared Subgraph Discovery", "Cross-model Graph Comparison"];
const key = (row: (typeof audit.factor_audit.shortlist)[number]) => `${row.id}/${row.matrix}`;
const number = (value: number | null | undefined, digits = 3) =>
  value == null ? "Unavailable" : value.toFixed(digits);
const projections: Record<string, MatrixType> = { q: "Q", k: "K", v: "V", o: "O", mlp_gate: "gate", mlp_up: "up", mlp_down: "down" };
const bookmarkKey = `aspd-uab-bookmarks-${audit.checkpoint.manifest_sha256}`;

function download() {
  const url = URL.createObjectURL(new Blob([JSON.stringify(audit, null, 2)], { type: "application/json" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: "gemma4-uab-100m-evidence.json" });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function loadBookmarks(): string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(bookmarkKey) ?? "[]");
    return Array.isArray(saved) ? saved.filter((id): id is string => typeof id === "string") : [];
  } catch {
    return [];
  }
}

export default function GemmaUab100M() {
  const [page, setPage] = useState<Page>(() =>
    new URLSearchParams(window.location.search).get("panel") === "motif"
      ? "Shared Subgraph Discovery" : "Component Explorer",
  );
  const [query, setQuery] = useState("");
  const [bank, setBank] = useState("all");
  const [partition, setPartition] = useState("all");
  const [id, select] = useState("MID-5326/L16.o");
  const [bookmarks, setBookmarks] = useState(loadBookmarks);
  const [onlyBookmarked, setOnlyBookmarked] = useState(false);
  const { checkpoint, heldout, factor_audit: factors } = audit;
  const candidates = factors.shortlist.filter(row => {
    const text = `${key(row)} ${row.component} ${row.partition}`.toLowerCase();
    return text.includes(query.trim().toLowerCase())
      && (bank === "all" || row.bank === bank)
      && (partition === "all" || row.partition === partition)
      && (!onlyBookmarked || bookmarks.includes(key(row)));
  });
  const chosen = candidates.find(row => key(row) === id) ?? candidates[0];
  const matrix = heldout.matrices.find(row => row.matrix === chosen?.matrix);
  function toggleBookmark(selected: string) {
    const next = bookmarks.includes(selected) ? bookmarks.filter(item => item !== selected) : [...bookmarks, selected];
    setBookmarks(next);
    localStorage.setItem(bookmarkKey, JSON.stringify(next));
  }

  return <main className="uab-evidence">
    <header>
      <h2>Gemma 4 UAB · 100M checkpoint</h2>
      <p>Gemma 4 E4B IT ↔ Insecure Code · {checkpoint.exposures.toLocaleString()} anchors · step {checkpoint.step.toLocaleString()} · L16–23</p>
      <button onClick={download}>Export measured evidence</button>
    </header>
    <nav aria-label="Gemma 4 evidence views">
      {pages.map(tab => <button key={tab} aria-pressed={tab === page} onClick={() => setPage(tab)}>{tab}</button>)}
    </nav>
    {page === "Component Explorer" && <>
      <p>The shortlist ranks physical operator differences within each measured matrix and partition. Behavioral associations and token-level contributions are unavailable.</p>
      <div className="uab-controls">
        <label>Component or matrix <input value={query} onChange={event => setQuery(event.target.value)} placeholder="MID-5326 or L16.o" /></label>
        <label>Bank <select value={bank} onChange={event => setBank(event.target.value)}><option value="all">All banks</option><option value="pre">PRE</option><option value="mid">MID</option></select></label>
        <label>Partition <select value={partition} onChange={event => setPartition(event.target.value)}><option value="all">Both partitions</option><option value="shared">Shared</option><option value="delta">Delta</option></select></label>
        <label><input type="checkbox" checked={onlyBookmarked} onChange={event => setOnlyBookmarked(event.target.checked)} /> Bookmarked</label>
      </div>
      <div className="uab-browser">
        <div aria-label="Ranked physical components" className="uab-list">
          {candidates.length === 0 && <p>No components in the exported shortlist match these filters.</p>}
          {candidates.map(row => <button key={key(row)} aria-pressed={chosen === row} onClick={() => select(key(row))}>
            <strong>{row.id} · {row.matrix}</strong>
            <small>{row.partition} #{row.within_matrix_partition_rank} · Δ norm {number(row.operator_delta_norm)}</small>
          </button>)}
        </div>
        {chosen && matrix && <article>
          <h3>{chosen.id} · {chosen.matrix}</h3>
          <button aria-pressed={bookmarks.includes(key(chosen))} onClick={() => toggleBookmark(key(chosen))}>Bookmark</button>
          {chosen.id === "MID-5825" && <button onClick={() => setPage("Shared Subgraph Discovery")}>Inspect L18 motif</button>}
          <dl>
            <dt>Reference operator norm</dt><dd>{number(chosen.reference_operator_norm)}</dd>
            <dt>Insecure Code operator norm</dt><dd>{number(chosen.target_operator_norm)}</dd>
            <dt>Operator difference norm</dt><dd>{number(chosen.operator_delta_norm)}</dd>
            <dt>Signed operator cosine</dt><dd>{number(chosen.operator_cosine)}</dd>
            <dt>Held-out matrix FVU · reference / target</dt><dd>{number(matrix.internal_fvu_pool_mean.reference)} / {number(matrix.internal_fvu_pool_mean.target)}</dd>
            <dt>Held-out Delta-only error · reference inputs</dt><dd>{number(matrix.delta.reference.all.delta.relative_squared_error)}</dd>
            <dt>Document-bootstrap 95% interval</dt><dd>{matrix.delta_bootstrap.reference.relative_squared_error_95?.map(value => number(value)).join(" to ") ?? "Unavailable"}</dd>
            <dt>Native causal intervention</dt><dd>Unavailable</dd>
          </dl>
          <ResearchNotesEditor key={key(chosen)} targets={["reference", "target"].map(modelId => ({
            checkpoint: checkpoint.manifest_sha256, gateId: chosen.id, scope: "component",
            modelId, layer: matrix.layer, matrix: projections[matrix.projection],
          }))} evidenceReference={`Training job ${checkpoint.training_job} · ${chosen.matrix}`} />
        </article>}
      </div>
    </>}
    {page === "Shared Subgraph Discovery" && <Suspense fallback={<p role="status">Loading measured motif…</p>}>
      <GemmaUab100MMotif />
    </Suspense>}
    {page === "Cross-model Graph Comparison" && <section>
      <h3>Matched physical matrix measurements</h3>
      <p>Directed graph comparisons are unavailable. FVU averages the four fixed pools. Both Delta columns compare the two operators on identical inputs from the named owner.</p>
      <div className="uab-overflow"><table>
        <thead><tr><th>Matrix</th><th>Bank</th><th>Reference FVU</th><th>Target FVU</th><th>Delta-only error · reference inputs</th><th>Delta-only error · target inputs</th></tr></thead>
        <tbody>{heldout.matrices.map(row => <tr key={row.matrix}>
          <th scope="row">{row.matrix}</th><td>{row.bank.toUpperCase()}</td>
          <td>{number(row.internal_fvu_pool_mean.reference)}</td><td>{number(row.internal_fvu_pool_mean.target)}</td>
          <td>{number(row.delta.reference.all.delta.relative_squared_error)}</td><td>{number(row.delta.target.all.delta.relative_squared_error)}</td>
        </tr>)}</tbody>
      </table></div>
    </section>}
    <details>
      <summary>Coverage and provenance</summary>
      <p>{heldout.pools} fixed pools, {heldout.documents} distinct documents, {heldout.document_pool_entries} document entries across pools. Global held-out gate metrics are unavailable because the release contains pool summaries.</p>
      <dl>
        <dt>Checkpoint SHA-256</dt><dd>{checkpoint.manifest_sha256}</dd>
        <dt>Held-out report SHA-256</dt><dd>{heldout.sha256}</dd>
        <dt>Verified factor shards</dt><dd>{factors.verified_shards}</dd>
      </dl>
    </details>
  </main>;
}
