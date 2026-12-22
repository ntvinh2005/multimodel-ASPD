"""Win32 Gloo may auto-select an unroutable adapter on multi-homed hosts."""

import os


def backend():
    if os.name != "nt":
        return "gloo"
    import torch.distributed as dist

    def loopback(store, rank, size, timeout):
        options = dist.ProcessGroupGloo._Options()
        options._timeout = timeout
        options._devices = [dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")]
        return dist.ProcessGroupGloo(store, rank, size, options)

    if not hasattr(dist.Backend, "LOCAL_GLOO"):
        dist.Backend.register_backend("local_gloo", loopback, devices=["cpu"])
    return "local_gloo"
