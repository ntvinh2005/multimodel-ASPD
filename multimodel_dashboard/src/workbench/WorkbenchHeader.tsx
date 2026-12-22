import { CircuitLibraryButton } from "./CircuitLibrary";
import { ResearchNotesLibrary } from "./ResearchNotesView";

export type CircuitView = "natural" | "induction" | "negation" | "open-ended" | "layer-coherence" | "experiment-c" | "experiment-d" | "gemma-uab-100m";

export default function WorkbenchHeader({ title, view, onChangeView, checkpoint, onOpenCandidate }: {
  title: string;
  view: CircuitView;
  onChangeView: (view: CircuitView) => void;
  checkpoint?: string;
  onOpenCandidate: (id: string) => void;
}) {
  return <header className="uw-header">
    <div><span className="uw-kicker">MULTI-MODEL ASPD</span><h1>{title}</h1></div>
    <div className="uw-header-actions">
      <label className="uw-circuit-select">
        <span>CIRCUIT / EVALUATION VIEW</span>
        <select aria-label="Circuit or evaluation view" value={view} onChange={event => onChangeView(event.target.value as CircuitView)}>
          <option value="natural">Natural Validation</option>
          <option value="induction">Induction</option>
          <option value="negation">Negation</option>
          <option value="open-ended">Open-ended Discovery</option>
          <option value="layer-coherence">Layer Functional Coherence</option>
          <option value="experiment-c">Experiment C · OLMo 2</option>
          <option value="experiment-d">Experiment D · Gemma–Meditron</option>
          <option value="gemma-uab-100m">Gemma 4 UAB · 100M evidence</option>
        </select>
      </label>
      <ResearchNotesLibrary buttonLabel="Notes library" onOpenCandidate={onOpenCandidate} />
      <CircuitLibraryButton checkpoint={checkpoint} />
    </div>
  </header>;
}
