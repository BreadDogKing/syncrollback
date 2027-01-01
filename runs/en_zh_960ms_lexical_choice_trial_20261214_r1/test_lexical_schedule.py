from collections import Counter

import pytest

from lexical_schedule import ACCUM, STEPS, WORLD, matched_schedule


def test_matched_schedule_has_equal_budgets_and_no_talk_leakage():
    manifest = [f"talk_{index}" for index in range(400)]
    choices = {f"choice_{index}": f"talk_{index}" for index in range(4)}
    forbidden = set(manifest[4:14])
    schedule = matched_schedule(manifest, choices, forbidden)
    assert schedule == matched_schedule(manifest, dict(reversed(list(choices.items()))), forbidden)
    main = [position for step in schedule for rank in step["main"] for position in rank]
    assert len(main) == len(set(main)) == STEPS * WORLD * ACCUM
    assert {manifest[position] for position in main}.isdisjoint(forbidden | set(choices.values()))
    assert Counter(ident for step in schedule for ident in step["aux"]) == dict.fromkeys(choices, STEPS * WORLD // 4)


@pytest.mark.parametrize("choice_talks,forbidden", [(dict.fromkeys(range(4), "same"), set()),
                                                    ({str(index): str(index) for index in range(4)}, {"1"})])
def test_matched_schedule_rejects_nonindependent_or_heldout_choices(choice_talks, forbidden):
    with pytest.raises(ValueError, match="unique eligible"):
        matched_schedule([str(index) for index in range(999)], choice_talks, forbidden)
