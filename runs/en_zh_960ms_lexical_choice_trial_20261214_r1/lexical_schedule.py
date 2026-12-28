"""Shared data ordering for the two lexical preference arms."""

import random


WORLD, ACCUM, STEPS, SEED = 8, 4, 8, 20261214
PEAK_LR = 1e-5
ARMS = {"control": 0.0, "preference": 0.5}


def matched_schedule(manifest_talks, choice_talks, forbidden_talks):
    choice_owners = set(choice_talks.values())
    if len(choice_talks) < 4 or len(choice_talks) != len(choice_owners) or choice_owners & forbidden_talks:
        raise ValueError("Need at least four unique eligible choice talks")
    allowed = [index for index, talk in enumerate(manifest_talks) if talk not in forbidden_talks | choice_owners]
    if len(allowed) < STEPS * WORLD * ACCUM or len(choice_talks) > STEPS * WORLD:
        raise ValueError("Insufficient primary rows or auxiliary exposure budget")
    generator = random.Random(SEED)
    main = iter(generator.sample(allowed, STEPS * WORLD * ACCUM))
    choices = sorted(choice_talks)
    generator.shuffle(choices)
    auxiliary = (choices * ((STEPS * WORLD + len(choices) - 1) // len(choices)))[:STEPS * WORLD]
    return [{"step": step + 1, "main": [[next(main) for _ in range(ACCUM)] for _ in range(WORLD)],
             "aux": auxiliary[step * WORLD:(step + 1) * WORLD]} for step in range(STEPS)]
