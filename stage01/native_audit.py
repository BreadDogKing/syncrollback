"""Receipt-only PR14 archive audit. No answer parsing, migration or re-signing."""
import argparse
from pathlib import Path
import re

from stage01.check_safety_source import SOURCE
from stage01.native_session import check, decode, digest, timestamp, verify, encode, seal, instant

HEADS = ("cb68f3353d20e5e53009137c6d9805d2182db75c53ad30715142797a1152762c",
         "0e5178b1a417e9b13f942d715b6348e05bb1e90fc7ecf6bbcf2732969bc7f54d")
CUSTODY = "d42ff3b4d80ff6225ecb48e3854f6cf1e64588d12f5b19b30b01a5f367dd0fd8"


def pin(value):
    check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Expected SHA-256")
    return value


def roster_from_custody(folder):
    from cryptography.fernet import Fernet
    data = (folder/"private.bin").read_bytes()
    check(digest(data) == CUSTODY, "Unrecognized issuance")
    vault = decode(Fernet((folder/"custodian.key").read_bytes()).decrypt(data))
    check(vault["source"] == SOURCE, "Source drift")
    return dict(issued=vault["issued"], lanes=[
        dict(nonce=lane["nonce"], public=lane["public"], start=lane["start"],
             stages=[s["stage_sha"] for s in lane["stages"][:9]],
             boxes=[digest(s["box"].encode()) for s in lane["stages"][:9]]) for lane in vault["lanes"]])


def starts(roster):
    lanes = roster["lanes"]
    check(len(lanes) == 2 and len({pin(l["nonce"]) for l in lanes}) ==
          len({pin(l["public"]) for l in lanes}) == 2, "Two distinct lanes required")
    result = []
    for lane in lanes:
        value = digest(encode([SOURCE, lane["nonce"], roster["issued"], lane["public"]]))
        check(lane["start"] == value, "Incorrect initial link")
        result.append(value)
    return result


def verify_prefix(relay, roster, heads, answers=None):
    previous = starts(roster)
    last = timestamp(roster["issued"])
    check(len(list(relay.glob("*.seal"))) == 18, "Unexpected legacy receipts")
    declarations, receipts = {}, []
    for j in range(9):
        times, current = [], []
        for i, lane in enumerate(roster["lanes"]):
            path = relay/f"{lane['nonce']}-{j:02}.seal"
            check(path.is_file() and not path.is_symlink(), "Missing or nonregular seal")
            raw = path.read_bytes()
            event = verify(lane["public"], raw)
            utc = timestamp(event["utc"])
            check(utc > last and event["issue_nonce"] == lane["nonce"] and type(event["index"]) is int
                  and event["index"] == j and pin(event["stage_sha"]) == lane["stages"][j]
                  and event["prev_sha256"] == previous[i] and event["peer_prev"] == previous[1-i],
                  "Invalid legacy seal order")
            declaration = pin(event["declaration_sha"])
            check(declarations.setdefault(i, declaration) == declaration, "Declaration changed")
            check(digest(event["box"].encode()) == pin(lane["boxes"][j]), "Box drift")
            answer = pin(event["answer_sha"])
            if answers is not None:
                check(answer == digest((answers[i]/f"{j:02}.json").read_bytes()), "Answer hash mismatch")
            times.append(utc)
            current.append(digest(raw))
            receipts.append(dict(lane=i, index=j, utc=event["utc"], seal_sha256=digest(raw),
                                 answer_sha256=answer, declaration_sha256=declaration))
        last, previous = max(times), current
    check(tuple(previous) == tuple(heads), "Unexpected chain heads")
    return dict(status="VERIFIED_REVOKED", heads=previous, count=len(receipts), receipts=receipts,
                roster_sha256=digest(encode(roster)), signed_answer_hashes=True,
                raw_answers_rehashed=answers is not None, utc=instant())


def audit(authorization, expected, directory, relay, answers=None):
    raw = authorization.read_bytes()
    check(digest(raw) == pin(expected), "Unpinned authorization")
    decision = decode(raw)
    check(decision["action"] == "VERIFY_PREFIX_ONLY" and decision["custodian"].strip()
          and tuple(decision["heads"]) == HEADS, "Missing custodial instruction")
    data = directory.read_bytes()
    check(digest(data) == decision["roster_sha256"], "Unpinned public roster")
    result = verify_prefix(relay, decode(data), HEADS, answers)
    return dict(result, authorization=expected, custody=CUSTODY)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("authorization", "roster", "relay", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--answers", type=Path, nargs=2)
    args = p.parse_args()
    receipt = audit(args.authorization, args.pin, args.roster, args.relay, args.answers)
    print("VERIFIED_REVOKED", seal(args.output, encode(receipt)))
