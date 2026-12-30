"""Llama residual-stream interchange with native recipient cache and an aligned donor."""
from contextlib import contextmanager
from hashlib import sha256

import torch


def layer(model, index):
    return model.model.layers[index]


def residual(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def replace(args, kwargs, new):
    return ((new, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": new})


class Captured(Exception):
    pass


@torch.no_grad()
def capture(model, ids, boundary, common_l12=None):
    """Run only the causal prefix up to the requested pre-normalization residual."""
    stash = []
    mask = torch.ones_like(ids)

    def stop(_mod, args, kwargs):
        stash.append(residual(args, kwargs).detach().clone())
        raise Captured()

    def start(_mod, args, kwargs):
        old = residual(args, kwargs)
        if common_l12.shape != old.shape or common_l12.dtype != old.dtype:
            raise ValueError("Invalid shared L12 residual")
        return replace(args, kwargs, common_l12)

    hooks = []
    try:
        if common_l12 is not None:
            if boundary != 20:
                raise ValueError("Shared input is only used on L20 readout")
            hooks.append(layer(model, 12).register_forward_pre_hook(start, with_kwargs=True))
        hooks.append(layer(model, boundary).register_forward_pre_hook(stop, with_kwargs=True))
        try:
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        except Captured:
            pass
        if len(stash) != 1 or stash[0].shape[:2] != ids.shape:
            raise ValueError("Donor boundary did not capture the aligned positions")
        return stash[0]
    finally:
        for hook in reversed(hooks):
            hook.remove()


def matched_delta(old, incoming, seed):
    delta = incoming.float() - old.float()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    signs = (2 * torch.randint(2, (delta.shape[-1],), generator=rng) - 1).to(delta.device)
    signs = signs.to(delta.dtype)
    return (old.float() + delta * signs).to(old.dtype)


@contextmanager
def fixed_residual(model, boundary, value):
    def hook(_mod, args, kwargs):
        old = residual(args, kwargs)
        n = value.shape[1]
        if (value.shape[0] != old.shape[0] or value.shape[2:] != old.shape[2:]
                or n > old.shape[1] or value.dtype != old.dtype or value.device != old.device):
            raise ValueError("Boundary edit changed residual geometry")
        return replace(args, kwargs, torch.cat((value, old[:, n:]), dim=1))

    handle = layer(model, boundary).register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def seed_for(key):
    return int.from_bytes(sha256(key.encode()).digest()[:8], "big") % (2**63)


@contextmanager
def interchange(actor, donor, prompt_count, mode, control, key):
    """Capture from the same realized text history, without a donor-sampled continuation."""
    if mode not in ("prefill", "full") or control not in ("swap", "noop", "matched"):
        raise ValueError("Unknown interchange arm")
    if control == "noop" and actor is not donor or control != "noop" and actor is donor:
        raise ValueError("No-op requires the self donor and other arms require a different donor")
    tokens = None
    active = None
    norms = []
    calls = 0

    def incoming(_module, args, kwargs):
        nonlocal tokens, active, calls
        ids = kwargs.get("input_ids") if not args else args[0]
        mask = kwargs.get("attention_mask")
        if ids is None or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("Expected one aligned Llama sequence")
        n = ids.shape[1]
        prior = 0 if tokens is None else tokens.shape[1]
        total = prior + n
        if mask is not None and (mask.shape != (1, total) or not bool((mask == 1).all())):
            raise ValueError("Attention padding or cache history mismatch")
        for field in ("cache_position", "position_ids"):
            position = kwargs.get(field)
            if position is not None and not torch.equal(
                    position.flatten(), torch.arange(prior, total, device=ids.device)):
                raise ValueError(f"Unaligned {field}")
        if calls and n != 1:
            raise ValueError("Decode must pass precisely the current token")
        tokens = ids if tokens is None else torch.cat((tokens, ids), dim=1)
        calls += 1
        active = None
        if control == "noop":
            active = "self" if calls == 1 or mode == "full" else None
        elif calls == 1:
            limit = prompt_count if mode == "prefill" else n
            if limit > n:
                raise ValueError("Invalid prompt boundary")
            active = capture(donor, tokens[:, :limit], 12)
        elif mode == "full":
            active = capture(donor, tokens, 12)[:, -n:]

    def edit(_module, args, kwargs):
        if active is None:
            return None
        old = residual(args, kwargs)
        if isinstance(active, str):
            return replace(args, kwargs, old.clone())
        n = active.shape[1]
        prefix = old[:, :n]
        if active.shape != prefix.shape or active.dtype != prefix.dtype or active.device != prefix.device:
            raise ValueError("Donor and recipient residuals do not share a physical basis")
        new = matched_delta(prefix, active, seed_for(key)) if control == "matched" else active
        actual = (new.float() - prefix.float()).norm()
        requested = (active.float() - prefix.float()).norm()
        norms.append(torch.stack((requested, actual)))
        return replace(args, kwargs, torch.cat((new, old[:, n:]), dim=1))

    with actor.register_forward_pre_hook(incoming, with_kwargs=True), layer(actor, 12).register_forward_pre_hook(edit, with_kwargs=True):
        yield norms
