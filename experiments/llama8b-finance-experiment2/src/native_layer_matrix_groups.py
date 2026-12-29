"""Freeze projection and leave-one-layer tests when A2 did not retain a region's behavior."""

import argparse
from pathlib import Path

from authentic_followup_packet import write_new
from freeze_tasks import digest, read
from native_layer_plan import build, layer, make_scope, matrix_scopes, scope_switches, validated_reference


def projection_controls(region):
    groups = [{**scope, "priority_generation_only": False}
              for scope in matrix_scopes("matrices", [region])]
    for projection in ("q", "k", "v", "o", "gate", "up", "down"):
        sites = [site for site in region["modules"] if site.endswith(f".{projection}_proj")]
        groups.append(make_scope(f'{region["id"]}_{projection}', sites, parent=region["id"]))
    for omit in region["layers"]:
        sites = [site for site in region["modules"] if layer(site) != omit]
        groups.append(make_scope(f'{region["id"]}_without_{omit}', sites, parent=region["id"]))
    return groups


def freeze(packet, reference, regions_path, layers_path, a1_decision_path, a2_decision_path):
    p, ref = validated_reference(packet, reference)
    a1, a2, a2_decision = map(read, (regions_path, layers_path, a2_decision_path))
    frozen_a2 = build(packet, reference, "layers", regions_path, a1_decision_path)
    if (a2["stage"] != "layers" or a2["status"] != "NATIVE_LOCALIZATION_COMPLETE"
            or a2["scope_spec"] != frozen_a2["scopes"]
            or any(a2[key] != frozen_a2[key] for key in ("reference_sha256", "snapshot", "native_hashes"))
            or a2_decision["result_sha256"] != digest(layers_path)
            or scope_switches(p, ref, a2, a2_decision)):
        raise ValueError("Projection controls require the completed A2 action readback without a retained switch")

    decision = read(a1_decision_path)
    regions = scope_switches(p, ref, a1, decision)
    if len(regions) != 1 or decision["result_sha256"] != digest(regions_path):
        raise ValueError("Projection controls require one verified region with an observed action switch")

    plan = build(packet, reference)
    return {**plan, "stage": "matrices", "parent_result_sha256": digest(layers_path),
            "decision_sha256": digest(a2_decision_path), "region_result_sha256": digest(regions_path),
            "region_decision_sha256": digest(a1_decision_path), "scopes": projection_controls(regions[0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "reference", "regions", "layers", "a1_decision", "a2_decision", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_new(args.output, freeze(args.packet, args.reference, args.regions, args.layers,
                                  args.a1_decision, args.a2_decision))
