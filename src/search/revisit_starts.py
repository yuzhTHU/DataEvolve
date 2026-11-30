"""Fixed first-round comparisons for next-frame increment prediction."""


def revisit_initial_candidates(node_count, operations):
    """Add a single trace, its spatial alternative and a filter with known memory.

    The search engine evaluates the identity separately. The narrowband reference
    uses a fixed period and decay in frames, irrespective of the measured scores.
    """
    starts = []
    mean = [{"op": "node_mean"}] if node_count > 1 and "node_mean" in operations else []
    if mean:
        starts.append(mean)
    if node_count > 1 and "sample_nodes" in operations:
        starts.append([{"op": "sample_nodes", "count": 1, "seed": 0}])
    if "causal_narrowband" in operations and (node_count == 1 or mean):
        starts.append([*mean, {"op": "causal_narrowband", "period": 32, "half_life": 8}])
    return starts
