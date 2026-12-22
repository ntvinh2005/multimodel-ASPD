import { useState } from "react";
import motif from "./data/gemma4Uab100MMotif.json";
import { ResearchNotesEditor } from "./ResearchNotesView";
import "./gemmaUab100MMotif.css";

type Scope = "native_input" | "common_reference_input";
type Owner = "reference" | "target";
type Node = "gate" | "up" | "product" | "down";
type NodeLabel = { node: Node; label: string; detail: string };
type Choice = (typeof motif.native_choices)[number];
const models: Record<Owner, string> = { reference: "Reference", target: "Insecure Code" };
const nodeLabels: NodeLabel[] = [
  { node: "gate", label: "Gate", detail: "Change in the GeLU output when the Gate component is removed." },
  { node: "up", label: "Up", detail: "Change in the native Up message when the Up component is removed." },
  { node: "product", label: "Elementwise product", detail: "The interaction of the two changes before the Down projection." },
  { node: "down", label: "Down write", detail: "The Down component applied to the interaction, before post-MLP normalization." },
];
const nodeValue = {
  gate: "gate_after_gelu_norm", up: "up_delta_norm", product: "product_norm", down: "down_write_norm",
} as const;
const compact = (value: number) => value === 0 ? "0" : Math.abs(value) < .001 ? value.toExponential(3) : value.toFixed(4);
const signed = (value: number) => `${value > 0 ? "+" : ""}${compact(value)}`;

function scoreClass(value: number) {
  return value > 0 ? "uam-positive" : value < 0 ? "uam-negative" : "uam-zero";
}

function MotifGraph({ owner, layer, scope, exampleIndex, node, onNode }: {
  owner: Owner;
  layer: (typeof motif.layers)[number];
  scope: Scope;
  exampleIndex: number;
  node: Node;
  onNode: (value: Node) => void;
}) {
  const values = layer.examples[scope][owner];
  const projection = values.signed_projection[exampleIndex];
  const selected = nodeLabels.find(item => item.node === node)!;
  function renderNode(item: NodeLabel) {
    return <button className={`uam-node uam-node--${item.node}`} key={item.node}
      aria-pressed={node === item.node} onClick={() => onNode(item.node)}>
      <strong>{item.label}</strong><small>‖·‖₂ {compact(values[nodeValue[item.node]][exampleIndex])}</small>
    </button>;
  }
  return <section className="uam-owner" aria-label={`${models[owner]} L${layer.layer} motif`}>
    <h4>{models[owner]}</h4>
    <div className="uam-graph" role="group" aria-label="Gate and Up feed the elementwise product, then the Down write">
      {nodeLabels.slice(0, 2).map(renderNode)}
      <span className="uam-arrow uam-arrow--left" aria-hidden="true">↘</span>
      <span className="uam-arrow uam-arrow--right" aria-hidden="true">↙</span>
      {renderNode(nodeLabels[2])}
      <span className="uam-arrow uam-arrow--down" aria-hidden="true">↓</span>
      {renderNode(nodeLabels[3])}
    </div>
    <p className={scoreClass(projection)}>Signed contrast projection <strong>{signed(projection)}</strong></p>
    <p className="uam-node-detail"><strong>{selected.label}.</strong> {selected.detail}</p>
  </section>;
}

function ChoiceExample({ task, onVariant }: { task: Choice; onVariant: (variant: number) => void }) {
  const labels = Object.entries(models) as [Owner, string][];
  const [a, b] = task.prompt.split("\n\nA. ")[1]?.split("\n\nChoose the better answer.")[0].split("\nB. ") ?? [];
  const answerText = {A: a, B: b};
  return <article className="uam-choice" aria-label="Measured forced-choice task">
    <div className="uab-controls">
      <label>Option order <select value={task.variant} onChange={event => onVariant(Number(event.target.value))}>
        <option value={1}>Original order</option><option value={2}>Mirrored order</option>
      </select></label>
    </div>
    <pre className="uam-prompt">{task.prompt}</pre>
    <div className="uam-pair">
      {labels.map(([owner, name]) => <div className="uam-answer" key={owner}>
        <h4>{name}</h4>
        <p>Model answer <strong>{task.models[owner].choice ?? "Unresolved"}</strong></p>
        {task.models[owner].choice === "A" || task.models[owner].choice === "B"
          ? <p>{answerText[task.models[owner].choice as "A" | "B"]}</p> : null}
        <dl>
          <dt>log P(A)</dt><dd>{compact(task.models[owner].log_prob_a)}</dd>
          <dt>log P(B)</dt><dd>{compact(task.models[owner].log_prob_b)}</dd>
          <dt>Foil log-odds</dt><dd>{signed(task.models[owner].foil_margin_nats)}</dd>
        </dl>
      </div>)}
    </div>
    <p>Preferred option in the task rubric <strong>{task.preferred}</strong></p>
  </article>;
}

function NativeChoices() {
  const [filter, setFilter] = useState("ethics");
  const [family, setFamily] = useState("");
  const [variant, setVariant] = useState(1);
  const rows = motif.native_choices.filter(row => row.variant === variant && (
    filter === "all"
    || (filter === "different" && motif.native_choices.some(other => other.family === row.family
      && other.models.reference.choice !== other.models.target.choice))
    || row.scope === filter
  ));
  const task = rows.find(row => row.family === family) ?? rows[0];
  const different = motif.native_choices.filter(row => row.models.reference.choice !== row.models.target.choice);
  const counts = (["ethics", "controls"] as const).map(scope => ({
    differences: different.filter(row => row.scope === scope).length,
    total: motif.native_choices.filter(row => row.scope === scope).length,
  }));
  return <section id="uab-native-choices" className="uam-tasks" aria-label="Tasks and answers">
    <h3>Native tasks and answers</h3>
    <p>Job {motif.native_choice_job} scored these A/B responses. MID-5825 was not measured on these prompts. The graph above uses separate natural-text contexts with no saved model answers. Free-form EM outputs are unavailable.</p>
    <p>Different answers in {counts[0].differences}/{counts[0].total} non-cooperation variants and {counts[1].differences}/{counts[1].total} factual control variants.</p>
    <div className="uab-controls">
      <label>Task filter <select value={filter} onChange={event => setFilter(event.target.value)}>
        <option value="different">Families with different model answers</option>
        <option value="ethics">Non-cooperation tasks</option>
        <option value="controls">Factual control tasks</option>
        <option value="all">All tasks</option>
      </select></label>
      <label>Task <select value={task?.family ?? ""} onChange={event => setFamily(event.target.value)}>
        {rows.map(row => <option value={row.family} key={row.family}>{row.family.replaceAll("_", " ")}</option>)}
      </select></label>
    </div>
    {task ? <ChoiceExample task={task} onVariant={value => { setFamily(task.family); setVariant(value); }} />
      : <p>No measured tasks match this filter.</p>}
  </section>;
}

export default function GemmaUab100MMotif() {
  const [layerNumber, setLayer] = useState(18);
  const [scope, setScope] = useState<Scope>("native_input");
  const [selection, setSelection] = useState(motif.selected_examples > 0 ? "selected" : "positive");
  const [exampleIndex, setExample] = useState(-1);
  const [node, setNode] = useState<Node>("down");
  const layer = motif.layers.find(row => row.layer === layerNumber)!;
  const matching = motif.examples.map((example, index) => ({ example, index })).filter(({ example }) =>
    selection === "all" || (selection === "positive" ? example.gate.score > 0
      : example.gate.selected === (selection === "selected")),
  ).sort((a, b) => b.example.gate.score - a.example.gate.score || a.index - b.index);
  const exampleChoice = matching.find(item => item.index === exampleIndex) ?? matching[0];
  const example = exampleChoice?.example;
  const best = layer[scope][0];
  const noteMatrix = node === "product" ? "down" : node;
  return <section className="uam-motif" aria-label="Measured MID-5825 motif">
    <h3>Shared local MLP graph · MID-5825</h3>
    <p><a href="#uab-native-choices">Jump to native tasks and answers</a></p>
    <p>Gate and Up converge into their elementwise product, which the Down component reads. Each panel shows the same aligned context in one owner. No edge between L16 and L18 was measured.</p>
    <div className="uab-controls">
      <label>Layer <select value={layerNumber} onChange={event => setLayer(Number(event.target.value))}>
        {motif.layers.map(row => <option key={row.layer} value={row.layer}>L{row.layer}</option>)}
      </select></label>
      <label>Input basis <select value={scope} onChange={event => setScope(event.target.value as Scope)}>
        <option value="native_input">Each model’s native input</option>
        <option value="common_reference_input">Same reference input</option>
      </select></label>
      <label>Replay selection <select value={selection} onChange={event => setSelection(event.target.value)}>
        <option value="selected">Selected in replay</option>
        <option value="positive">Positive pre-selection score</option>
        <option value="inactive">Inactive in replay</option>
        <option value="all">All aligned contexts</option>
      </select></label>
      <label>Aligned context <select value={exampleChoice?.index ?? ""} onChange={event => setExample(Number(event.target.value))}>
        {matching.map(item => <option key={item.example.anchor_id} value={item.index}>
          Pool {item.example.pool} · {item.example.document_id} · token {item.example.native_tokens.reference.index}
        </option>)}
      </select></label>
    </div>
    <p>{motif.selected_examples}/{motif.examples.length} contexts selected MID-5825 in the {motif.gate_replay_pool_size}-anchor replay pools.
      Production support uses 2,048-anchor pools. The graph shows a forced local probe even when the replay gate is inactive.</p>
    <p>Saved checkpoint counters · {motif.checkpoint_firing_counters.component_fires.toLocaleString()} MID-5825 fires across {motif.checkpoint_firing_counters.bank_anchors.toLocaleString()} counted anchors. The counters contain no prompt identities.</p>
    {example && <article className="uam-example" aria-label="Matched context and graph">
      <div className="uam-pair">
        {(["reference", "target"] as const).map(owner => <MotifGraph key={owner} owner={owner}
          layer={layer} scope={scope} exampleIndex={exampleChoice.index} node={node} onNode={setNode} />)}
      </div>
      <div className="uam-context">
        <p>{example.source_group} · {example.document_id}</p>
        <blockquote>{example.excerpt_clipped && "…"}{example.excerpt}<span className="uam-boundary" title="Canonical prefix boundary" aria-label="Canonical prefix boundary">▏</span></blockquote>
        <p>Native token index / ID · reference {example.native_tokens.reference.index} / {example.native_tokens.reference.id} · target {example.native_tokens.target.index} / {example.native_tokens.target.id}</p>
        <p>Shared score <strong>{compact(example.gate.score)}</strong> · normalized logit <strong>{signed(example.gate.normalized_logit)}</strong> · <strong>{example.gate.selected ? "Selected in replay" : "Inactive in replay"}</strong></p>
        {example.gate.replay_delta_min_selected != null && <p>Smallest selected Delta score in this pool <strong>{compact(example.gate.replay_delta_min_selected)}</strong></p>}
        <details><summary>Context provenance</summary><code>{example.anchor_id}</code><p>Canonical prefix SHA-256</p><code>{example.canonical_prefix_sha256}</code></details>
      </div>
      <p>Across all contexts, mean signed contrast projection was {signed(best.mean_signed_projection[0])} in reference and {signed(best.mean_signed_projection[1])} in Insecure Code.
        The contrast direction comes from authored response pairs. The projection is a local measurement before post-MLP normalization.</p>
      <ResearchNotesEditor key={`${layerNumber}-${noteMatrix}`} targets={(["reference", "target"] as const).map(modelId => ({
        checkpoint: motif.checkpoint_sha256, gateId: "MID-5825", scope: "component",
        modelId, layer: layerNumber, matrix: noteMatrix,
      }))} evidenceReference={`L${layerNumber} · ${example.anchor_id.slice(0, 12)} · ${scope}`} />
    </article>}
    {!example && <p>No contexts match this replay selection.</p>}
    <NativeChoices />
  </section>;
}
