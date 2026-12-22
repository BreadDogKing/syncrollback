"""No model, no dataset, no optimizer. Two independent eight-rank HCCL groups."""
from datetime import timedelta
import argparse
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace

import torch

from stage01.paired_runtime import Residency
from stage01.paired_safety import ARMS, pin, publish, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("launch")
    parser.add_argument("--inject", choices=("none", "rank", "abort"), default="none")
    parser.add_argument("--seconds", type=int, default=6900)
    args = parser.parse_args()
    require(615 <= args.seconds <= 7000, "Probe must cover a greater-than-600 s wait")
    import torch_npu
    import torch.distributed as dist
    rank = int(os.environ["LOCAL_RANK"])
    require(int(os.environ["WORLD_SIZE"]) == torch.npu.device_count() == 8, "Eight local NPUs required")
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    timeout = timedelta(seconds=600)
    rendezvous = dist.rendezvous("env://", timeout=timeout)
    store, rid, size = next(rendezvous)
    store.set_timeout(timeout)
    dist.init_process_group("hccl", store=store, rank=rid, world_size=size, timeout=timeout)
    gate = SimpleNamespace(launch=pin(args.launch), root=args.root, arm=args.arm, rank=rank)
    runtime = Residency(gate, store, device)
    log = args.root/f"{runtime.key}.probe"
    started = time.monotonic()
    try:
        runtime.start()
        begin = time.monotonic()
        polls = []

        def heartbeat():
            elapsed = time.monotonic()-begin
            polls.append(elapsed)
            if args.arm == ARMS[0] and rank == 3 and elapsed >= args.seconds:
                if args.inject == "rank":
                    raise RuntimeError("Injected local failure")
                if args.inject == "abort":
                    publish(args.root/"ABORT", dict(reason="probe", utc=time.time()))
            return elapsed >= args.seconds

        runtime.begin_wait()
        runtime.until(heartbeat)
        token = torch.tensor([rank+1], dtype=torch.int32, device=device)
        dist.all_reduce(token)
        require(token.item() == 36, "Collective recovery failed")
        runtime.mutual(args.root, "probe_done", runtime.session)
        require(args.inject == "none", "Injection unexpectedly passed")
        publish(log, dict(polls=polls, resumed=True, updates=0, elapsed=time.monotonic()-started,
                          device=torch.npu.get_device_name(rank), host=socket.gethostname(),
                          torch=torch.__version__, torch_npu=torch_npu.__version__))
    except BaseException as exc:
        try:
            publish(args.root/"ABORT", dict(key=runtime.key, utc=time.time()))
        except FileExistsError:
            pass
        publish(log, dict(error=str(exc), exited=time.time(), elapsed=time.monotonic()-started, updates=0))
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
