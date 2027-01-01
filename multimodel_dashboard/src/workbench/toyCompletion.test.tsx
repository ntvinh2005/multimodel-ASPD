import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, it, vi } from "vitest";
import App from "../App";
import ToyCompletion from "./ToyCompletion";
import data from "./data/toyCompletion.json";

afterEach(() => vi.unstubAllGlobals());

it("shows failed Q1 and candidate evidence without promoting the desired claim", () => {
  const html = renderToStaticMarkup(<ToyCompletion />);
  expect(html).toContain("Model attribution remains unresolved");
  expect(html).toContain("0.5375");
  expect(html).toContain("CANDIDATE GRAPH");
  expect(html).toContain("insufficiently powered");
  expect(html).toContain("First-order context E");
  expect(html).toContain("Exact parent-ablation effect");
  expect(data.functional_faithfulness).toHaveLength(10);
  expect(data.functional_faithfulness.every(row => row.retention >= 0.95)).toBe(true);
  expect(data.Q1.Q1b_historical_reference.passed).toBe(false);
});

it("opens the self-contained arithmetic view from its query route", () => {
  vi.stubGlobal("window", { location: { search: "?toy-completion" } });
  const html = renderToStaticMarkup(<App />);
  expect(html).toContain("Arithmetic experiment notebook");
  expect(html).toContain("Final hybrid verification");
  expect(html).toContain("60.50%");
  expect(html).toContain("No-carry lower bound within 1 pp of native");
  expect(html).toContain("Native arithmetic amplification");
  expect(html).toContain("Direct transplantation from original nat_v1");
  expect(html).toContain("Causal verification of the M4 transplant");
  expect(html).toContain("Recipient-specific ASPD operator adaptation");
  expect(html).toContain("Donor-guided M4 transplantation");
  expect(html).toContain("Multi-position donor-guided improvement");
  expect(html).toContain("Robust transplant context policies");
  expect(html).toContain("Frozen confirmation");
  expect(html).toContain("Native headroom across all ten models");
  expect(html).toContain("Final cross-model circuit comparison");
  expect(html).toContain("Ten-model coverage");
  expect(html).toContain("Directed finite dependencies");
  expect(html).toContain("Distributed carry and circuit evidence");
  expect(html).toContain("Conditional carry transmission");
  expect(html).toContain("Arithmetic complexity and model coverage");
  expect(html).toContain("Conditional carry component localization");
  expect(html).toContain("M4 decisive E5 K/V experiment");
  expect(html).toContain("The E5 extension failed confirmation");
  expect(html).toContain("Native joint E5 K/V · clean recipient");
  expect(html).toContain("M4 four-transit circuit");
  expect(html).toContain("Incoming carry zero");
  expect(html).toContain("Ablate decisive branch");
  expect(html).toContain("M4 propagate and generate routes");
  expect(html).toContain("Joint edits at two transit positions");
  expect(html).toContain("Right circuit");
  expect(html).toContain("Right model");
  expect(html).toContain("Receiver replay");
  expect(html).toContain("Reduction in upstream transfer");
  expect(html).toContain(data.checkpoint_sha256);
});
