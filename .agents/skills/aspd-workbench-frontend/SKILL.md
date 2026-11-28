---
name: aspd-workbench-frontend
description: Implement, review, and verify frontend changes in the Multimodel ASPD Workbench, including measured graph, circuit discovery, and semantic discovery views.
---

# ASPD Workbench frontend

Use black text (`#000`) on white UI surfaces (`#fff`) throughout the Workbench. Explicitly set the
light color scheme, foreground, and background for new views and native form controls. Check
dropdowns and their options, search inputs, notes fields, graph canvases and SVG labels, and
loading and empty states. Legacy dashboard CSS can supply a dark background to unstyled controls.
The Workbench stays light when the browser or operating system prefers dark mode.

Reuse the existing layout, typography, and controls. Reserve color for data such as gate identity,
signed dependencies, measured heatmaps, and activation outlines. Use borders or outlines for
control selection. Preserve the existing sign, scale, and selection semantics.

## Discovery browser layout

Use the Semantic Supernode Discovery view as a reference for dense research workflows. Put a
searchable list in a narrow left column and the selection's detail in a wide right column.
On narrow screens, stack the list above the detail. Give list rows the identity, one or two
useful scores or counts, and a measured-graph indicator. Use the existing selection to update
the detail in place.

Lead with members and evidence. Put the member picker and provisional label beside the cluster
identity. Follow with browsable contribution examples that highlight the exact native token
and show the split, measured value, and independent document count. Keep the selected model,
component, and example easy to reach while opening advanced detail.

Use one compact toolbar for search, model, view, and availability filters. Keep OT heatmaps,
dendrograms, cut previews, and validation detail in collapsible sections. Label a preview cut
so the researcher can tell which partition supplied the measured graph.

Make graph scope visible beside the graph. Show the measured model and anchor, and keep this
anchor distinct from the activation example's anchor. When a cluster has a Taylor witness in
another model, identify the available model so an empty panel remains actionable. A filter
for clusters with any witness can still include clusters with no witness for the selected model.

## Verification

Build the production frontend and verify computed colors in the rendered Workbench in dark browser
preference. Check the served HTML and CSS on the active demo before reporting deployment.

Follow the [Research Workbench practices](../../../docs/multimodel/research_workbench_practices.md)
for graph provenance, interaction behavior, and release verification.
