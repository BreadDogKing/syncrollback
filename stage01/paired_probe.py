"""One authorized two-node HCCL test. No model or dataset imports."""
from datetime import timedelta
import argparse
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace

from stage01.paired_common import ARMS, abort, pin, publish, require, supervised
from stage01.paired_runtime import Residency

SCENARIOS = ("none", "rank", "abort", "slow", "hard_exit")


def duration(kind, seconds):
    require(kind in SCENARIOS and type(seconds) is int and (615 if kind == "none" else 1) <= seconds <= 7000,
            "Invalid explicit probe duration")
    return seconds


def poll(args, rank, state, begin):
    elapsed = time.monotonic()-begin
    state["polls"].append(elapsed)
    if elapsed < args.seconds:
        return False
    if args.arm == ARMS[0] and rank == 3 and args.inject != "none" and state["injected"] is None:
        state["injected"] = time.time()
        publish(args.root/"injection.json", state)
        if args.inject == "rank":
            raise RuntimeError("Injected local failure")
        if args.inject == "abort":
            abort(args.root, dict(reason="injected"))
        if args.inject == "hard_exit":
            publish(args.root/"fixed0.3.probe", dict(state, hard_exit=True, exited=time.time()))
            os._exit(73)
        if args.inject == "slow":
            time.sleep(45)
            state["delay_complete"] = time.time()
    # Other arm awaits the explicit fault, not a local success.
    return args.inject in ("none", "slow")


def run(args, rank, state):
    import torch
    import torch_npu
    import torch.distributed as dist
    duration(args.inject, args.seconds)
    require(int(os.environ["WORLD_SIZE"]) == torch.npu.device_count() == 8, "Eight local NPUs required")
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    state.update(device=torch.npu.get_device_name(rank), torch=torch.__version__, torch_npu=torch_npu.__version__)
    timeout = timedelta(seconds=600)
    rendezvous = dist.rendezvous("env://", timeout=timeout)
    store, rid, size = next(rendezvous)
    store.set_timeout(timeout)
    dist.init_process_group("hccl", store=store, rank=rid, world_size=size, timeout=timeout)
    gate = SimpleNamespace(launch=pin(args.launch), root=args.root, arm=args.arm, rank=rank)
    runtime = Residency(gate, store, device)
    runtime.start()
    begin = time.monotonic()
    runtime.begin_wait()
    runtime.until(lambda: poll(args, rank, state, begin))
    token = torch.tensor([rank+1], dtype=torch.int32, device=device)
    dist.all_reduce(token)
    require(token.item() == 36, "Collective recovery failed")
    runtime.mutual(args.root, "probe_done", runtime.session)
    require(args.inject in ("none", "slow"), "Injection unexpectedly passed")
    state["resumed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("launch")
    parser.add_argument("--inject", choices=SCENARIOS, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    duration(args.inject, args.seconds)
    rank = int(os.environ["LOCAL_RANK"])
    key = f"{args.arm}.{rank}"
    state = dict(probe_id=args.launch, key=key, host=socket.gethostname(), device=None, torch=None, torch_npu=None,
                 scenario=args.inject, seconds=args.seconds, started=time.time(), polls=[], injected=None,
                 updates=0, resumed=False)
    with supervised(args.root, key, lambda: dict(probe_id=args.launch)):
        try:
            run(args, rank, state)
        except BaseException as exc:
            state["error"] = type(exc).__name__
            abort(args.root, dict(key=key, error=state["error"]))
            raise
        finally:
            marker = args.root/"injection.json"
            if marker.exists():
                from stage01.paired_common import read
                state["job_injected"] = read(marker)[0]["injected"]
            state["exited"] = time.time()
            publish(args.root/(key+".probe"), state)
            import torch.distributed as dist
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
