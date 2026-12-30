"""Opt-in development safeguards. No change to the normal C2 or EOS policy."""
from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class BodyRecovery:
    active_frames: int
    body_floor: float
    candidate_floor: float
    stop_ceiling: float

    def __post_init__(self):
        if type(self.active_frames) is not int or self.active_frames < 1:
            raise ValueError("Require a positive number of unique speech frames")
        if any(not 0 < p <= 1 for p in (self.body_floor, self.candidate_floor, self.stop_ceiling)):
            raise ValueError("Invalid body recovery threshold")


class SpeechDebt:
    """Count each source frame once and reset only after committed body text."""

    def __init__(self, config, tokenizer, stops):
        self.config = config
        self.tokenizer = tokenizer
        self.stops = set(stops)
        self.active = 0
        self.frontier = 0
        self.body = None

    def observe(self, start, activity, *, final):
        end = start + len(activity)
        if not 0 <= start <= self.frontier <= end:
            raise ValueError("Discontinuous speech debt")
        fresh = activity[self.frontier - start:]
        if not all(isfinite(x) and 0 <= x <= 1 for x in fresh):
            raise ValueError("Invalid speech probability")
        self.frontier = end
        count = sum(x >= .5 for x in fresh)
        self.active += count
        return not final and count > 0 and self.active >= self.config.active_frames

    def committed(self, text):
        if any(c.isalnum() for c in text):
            self.active = 0

    def choose(self, probs, stop):
        """Called only for an actual first-position stop, never for later EOS."""
        if self.body is None:
            blocked = self.stops | set(self.tokenizer.all_special_ids)
            legal = []
            for idx in sorted(set(self.tokenizer.get_vocab().values()) - blocked):
                if not 0 <= idx < probs.numel():
                    continue
                text = self.tokenizer.decode([idx], skip_special_tokens=False)
                if "\ufffd" not in text and any(c.isalnum() for c in text):
                    legal.append(idx)
            self.body = torch.tensor(legal, dtype=torch.long, device=probs.device)
        if not self.body.numel():
            return None, 0.
        body = probs.index_select(0, self.body)
        mass = float(body.sum().item())
        best = int(body.argmax().item())
        cfg = self.config
        if (self.active < cfg.active_frames or not 0 <= stop <= cfg.stop_ceiling
                or not isfinite(mass) or mass < cfg.body_floor
                or not float(body[best].item()) >= cfg.candidate_floor):
            return None, mass
        return int(self.body[best].item()), mass


def restrict_tail(audit, state, *, acoustic, end, limit, protect_only):
    """Retain the C2 floor. Never infer debt from UNKNOWN or an open word."""
    units = state.history[-1][0] if state.history else []
    valid = sum(u.weight > 0 for u in units)
    target = acoustic
    reason = "c2"
    if protect_only:
        if audit["truncated_suffix"]:
            starts = [r["interval"][0] for r in audit["risk_evidence"] if r["risky"]]
            if starts:
                target = max(acoustic, end - min(starts))
                reason = "revoked"
    elif valid and not audit["clause_pause_flushed"] and not audit["coverage_update"]["observer_abstain"]:
        for start, right, status in reversed(state.intervals()):
            if status == "COVERED":
                break
            if status == "UNCOVERED" and end - acoustic - limit < right <= end - acoustic:
                target = max(target, min(audit["R_frames"], end - start))
                reason = "closed_uncovered"
    r = min(35, acoustic + limit, target)
    selection = audit["selection"]
    selection.update(original_R=audit["R_frames"], a=acoustic, e=r-acoustic, total=r,
                     guard=reason, valid_units=valid)
    selection["retention"]["R"] = r
    audit.update(keep_audio_frames=audit["keep_audio_frames"] + audit["R_frames"] - r,
                 a_frames=acoustic, e_frames=r-acoustic, R_frames=r)
