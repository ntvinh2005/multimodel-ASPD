"""Compact sufficient statistics for observed shared gate firing populations."""

import base64
import math
import struct
import zlib

PARTITIONS = ("all", "shared", "delta")


def pack_counts(counts):
    return base64.b64encode(zlib.compress(struct.pack(f"<{len(counts)}I", *counts), 1)).decode(
        "ascii"
    )


def unpack_counts(record):
    anchors, capacity, split = record["anchors"], record["capacity"], record.get("shared_capacity")
    if anchors < 1 or capacity < 1 or (split is not None and not 0 < split < capacity):
        raise ValueError("Invalid positive firing population")
    raw = zlib.decompress(base64.b64decode(record["counts_u32le_zlib"], validate=True))
    if len(raw) != capacity * 4:
        raise ValueError("Incomplete component firing counts")
    counts = struct.unpack(f"<{capacity}I", raw)
    if max(counts) > anchors:
        raise ValueError("Component firings exceed pool anchor count")
    return counts


def firing_record(counts, *, anchors, shared_capacity, slots, dead, support_histogram=None):
    partitions = ("all",) if shared_capacity is None else PARTITIONS
    return {
        "anchors": anchors,
        "capacity": len(counts),
        **({"shared_capacity": shared_capacity} if shared_capacity is not None else {}),
        "slots": dict(
            zip(partitions, slots if shared_capacity is None else (sum(slots), *slots), strict=True)
        ),
        "training_dead": dict(
            zip(partitions, dead if shared_capacity is None else (sum(dead), *dead), strict=True)
        ),
        "counts_u32le_zlib": pack_counts(counts),
        "support_histogram": support_histogram,
    }


def distribution(counts):
    total = sum(counts)
    capacity = len(counts)
    if total == 0:
        return {
            "effective_dictionary_size": 0.0,
            "top_1pct_share": 0.0,
            "top_5pct_share": 0.0,
            "top_10pct_share": 0.0,
            "fired_fraction": 0.0,
        }
    ordered = sorted(counts, reverse=True)
    probabilities = [count / total for count in counts if count]
    return {
        "effective_dictionary_size": math.exp(-sum(p * math.log(p) for p in probabilities)),
        "top_1pct_share": sum(ordered[: (capacity + 99) // 100]) / total,
        "top_5pct_share": sum(ordered[: (capacity + 19) // 20]) / total,
        "top_10pct_share": sum(ordered[: (capacity + 9) // 10]) / total,
        "fired_fraction": len(probabilities) / capacity,
    }


def aggregate_firings(records):
    if not records:
        raise ValueError("No measured firing pools")
    capacity, shared = records[0]["capacity"], records[0].get("shared_capacity")
    pooled = [unpack_counts(record) for record in records]
    if any((row["capacity"], row.get("shared_capacity")) != (capacity, shared) for row in records):
        raise ValueError("Incompatible dictionaries in a firing population")
    anchors = sum(row["anchors"] for row in records)
    combined = [sum(values) for values in zip(*pooled, strict=True)]
    stats = {"anchors": anchors, "pools": len(records)}
    partitions = {"all": slice(None)}
    if shared is not None:
        partitions.update(shared=slice(shared), delta=slice(shared, None))
    for partition, indices in partitions.items():
        counts = combined[indices]
        total, width = sum(counts), len(counts)
        slots = sum(row["slots"][partition] for row in records)
        dead = [row["training_dead"][partition] for row in records]
        if any(not 0 <= n <= width for n in dead) or any(
            sum(pool[indices]) > record["slots"][partition]
            for record, pool in zip(records, pooled, strict=True)
        ):
            raise ValueError("Inconsistent positive slots or training dead counts")
        hist = {}
        for row in records:
            entries = row.get("support_histogram")
            if entries is None:
                hist = None
                break
            for size, weight in entries[partition].items():
                hist[str(size)] = hist.get(str(size), 0) + weight
        if hist is not None and (
            sum(hist.values()) != anchors or sum(int(size) * n for size, n in hist.items()) != total
        ):
            raise ValueError("Per-anchor support histogram does not match firing population")
        stats[partition] = {
            "pooled_positive_firing_counts_u32le_zlib": pack_counts(counts),
            "per_anchor_positive_support_histogram": hist,
            "global": distribution(counts),
            "mean_per_pool_effective_dictionary_size": sum(
                distribution(pool[indices])["effective_dictionary_size"] for pool in pooled
            )
            / len(records),
            "selected_slots": slots,
            "positive_support": total,
            "mean_active_components_per_anchor": total / anchors,
            "positive_slot_utilization": total / slots if slots else None,
            "training_dead_feature_fraction_at_last_pool": dead[-1] / width,
        }
    return stats
