"""Causal prefix support and physical operator hooks for the final scope comparison."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager


SCOPES = ("all_active_prefill", "full_sequence")


class CachePositions:
    """Require HF to consume exactly the prompt and then one realized token at a time."""

    def __init__(self, prefix):
        self.prompt = tuple(prefix)
        self.ids = []

    def advance(self, ids, positions, has_cache):
        start = len(self.ids)
        expected = len(self.prompt) if start == 0 else 1
        if len(ids) != expected or list(positions) != list(range(start, start + expected)):
            raise ValueError("Unexpected generation input or absolute cache positions")
        if (start == 0 and tuple(ids) != self.prompt) or (start and not has_cache):
            raise ValueError("Wrong prefill prefix or missing autoregressive cache")
        self.ids.extend(ids)
        return start


@contextmanager
def sequence_hooks(model, prefix, scope, sites, plan):
    """Plan with hooks suspended on clean captures, then edit the live forward once.

    The plan sees only the consumed prefix. Later support never changes cached
    keys or values produced by earlier forwards.
    """
    import torch

    if scope not in SCOPES:
        raise ValueError("Unknown sequence intervention scope")
    clock = CachePositions(prefix)
    state = {"busy": False, "actions": {}, "seen": set()}
    steps = []

    def begin(_, args, kwargs):
        if state["busy"]:
            return
        if state["seen"] != set(state["actions"]):
            raise ValueError("Previous forward missed physical intervention sites")
        tokens = kwargs.get("input_ids", args[0] if args else None)
        positions = kwargs.get("cache_position")
        if tokens is None or positions is None or tokens.ndim != 2 or tokens.size(0) != 1:
            raise ValueError("Expected singleton HF generation with explicit cache positions")
        cache = kwargs.get("past_key_values")
        if cache is not None and cache.get_seq_length() != len(clock.ids):
            raise ValueError("KV cache length and consumed prefix disagree")
        start = clock.advance(tokens[0].tolist(), positions.tolist(), cache is not None)
        actions, events = (), ()
        if start == 0 or scope == "full_sequence":
            state["busy"] = True
            try:
                actions, events = plan(tuple(clock.ids), start)
            finally:
                state["busy"] = False
        by_site = defaultdict(list)
        for site, apply in actions:
            by_site[site].append(apply)
        if not set(by_site) <= sites:
            raise ValueError("Intervention escaped physical registry")
        state.update(actions=by_site, seen=set(), length=tokens.size(1))
        steps.append({"stage": "prefill" if start == 0 else "decode",
                      "start": start, "length": tokens.size(1), "events": list(events)})

    def edit(_, args, out, name):
        if state["busy"] or name not in state["actions"]:
            return out
        if name in state["seen"] or out.shape[:2] != (1, state["length"]):
            raise ValueError("Unexpected projection call shape or duplicate physical edit")
        state["seen"].add(name)
        x = args[0][0].float()
        change = sum(fn(x) for fn in state["actions"][name])
        if change.shape != out[0].shape or not torch.isfinite(change).all():
            raise ValueError("Invalid physical displacement")
        return (out.float() + change.unsqueeze(0)).to(out.dtype)

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(begin, with_kwargs=True).remove)
        for site in sites:
            def apply(module, args, out, name=site):
                return edit(module, args, out, name)
            stack.callback(model.get_submodule(site).register_forward_hook(apply).remove)
        yield steps
        if not steps or state["seen"] != set(state["actions"]):
            raise ValueError("Missing native generation or final physical intervention site")


def active_nodes(candidates, sites, gates):
    """Return all active physical occurrences at the current forward's anchors."""
    return [(site, c, i) for site, c in candidates
            for i in gates[sites[site]["bank"]][:, c].nonzero().flatten().tolist()]
