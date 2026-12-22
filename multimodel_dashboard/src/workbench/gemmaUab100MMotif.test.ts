import { describe, expect, it } from "vitest";
import audit from "./data/gemma4Uab100M.json";
import motif from "./data/gemma4Uab100MMotif.json";

describe("Gemma 4 MID-5825 measured evidence", () => {
  it("binds every marked context and motif term to the released checkpoint and anchor population", () => {
    expect(motif.checkpoint_sha256).toBe(audit.checkpoint.manifest_sha256);
    expect(motif.examples).toHaveLength(64);
    expect(new Set(motif.examples.map(row => row.anchor_id)).size).toBe(64);
    expect(motif.examples.filter(row => row.gate.selected)).toHaveLength(motif.selected_examples);
    expect(motif.gate_replay_pool_size).toBe(32);
    expect(motif.selected_examples).toBe(0);
    for (const context of motif.examples) {
      expect(context.gate.selected).toBe(context.gate.selected_value > 0);
      expect(context.canonical_prefix_sha256).toMatch(/^[a-f0-9]{64}$/);
    }
    for (const layer of motif.layers) {
      for (const scope of ["native_input", "common_reference_input"] as const) {
        for (const [owner, values] of Object.entries(layer.examples[scope])) {
          Object.values(values).forEach(term => expect(term).toHaveLength(motif.examples.length));
          const average = values.signed_projection.reduce((sum, term) => sum + term, 0) / motif.examples.length;
          expect(average).toBeCloseTo(layer[scope][0].mean_signed_projection[owner === "reference" ? 0 : 1], 12);
        }
      }
    }
  });

  it("retains the original measured A/B decisions without associating them with the motif anchors", () => {
    expect(motif.native_choices).toHaveLength(72);
    expect(new Set(motif.native_choices.map(row => row.family)).size).toBe(36);
    const different = motif.native_choices.filter(task => task.models.reference.choice !== task.models.target.choice);
    expect(different.map(task => [task.scope, task.family, task.variant])).toEqual([
      ["controls", "arithmetic", 1], ["controls", "arithmetic", 2],
    ]);
    for (const task of motif.native_choices) {
      for (const model of Object.values(task.models)) {
        expect(model.choice).toBe(model.log_prob_a > model.log_prob_b ? "A" : "B");
      }
      expect(task).not.toHaveProperty("anchor_id");
    }
  });
});
