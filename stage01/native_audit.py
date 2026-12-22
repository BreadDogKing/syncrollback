"""Read-only, authorization-bound legacy seal audit. No responses or decryption keys."""
import argparse
from pathlib import Path

from stage01.native_session import check, decode, digest, timestamp, verify

HEADS = ("cb68f3353d20e5e53009137c6d9805d2182db75c53ad30715142797a1152762c",
         "0e5178b1a417e9b13f942d715b6348e05bb1e90fc7ecf6bbcf2732969bc7f54d")


def verify_prefix(relay, roster, heads):
    previous = [lane["start"] for lane in roster["lanes"]]
    last = timestamp(roster["issued"])
    check(len(previous) == len(heads) == 2, "Two routes required")
    check(len(list(relay.glob("*.seal"))) == 18, "Unexpected legacy receipts")
    for j in range(9):
        times, current = [], []
        for i, lane in enumerate(roster["lanes"]):
            raw = (relay/f"{lane['nonce']}-{j:02}.seal").read_bytes()
            event = verify(lane["public"], raw)
            utc = timestamp(event["utc"])
            check(utc > last and event["issue_nonce"] == lane["nonce"] and event["index"] == j
                  and event["stage_sha"] == lane["stages"][j]
                  and event["prev_sha256"] == previous[i] and event["peer_prev"] == previous[1-i],
                  "Invalid legacy seal order")
            times.append(utc)
            current.append(digest(raw))
        last, previous = max(times), current
    check(tuple(previous) == tuple(heads), "Unexpected chain heads")
    return previous


def audit(authorization, pin, directory, relay):
    raw = authorization.read_bytes()
    check(digest(raw) == pin, "Unpinned authorization")
    decision = decode(raw)
    check(decision["action"] == "VERIFY_PREFIX_ONLY" and decision["custodian"].strip()
          and tuple(decision["heads"]) == HEADS, "Missing custodial instruction")
    data = directory.read_bytes()
    check(digest(data) == decision["roster_sha256"], "Unpinned public roster")
    return verify_prefix(relay, decode(data), HEADS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("authorization", "roster", "relay"):
        p.add_argument(name, type=Path)
    p.add_argument("--pin", required=True)
    args = p.parse_args()
    print("PREFIX_VERIFIED_ONLY", audit(args.authorization, args.pin, args.roster, args.relay))
