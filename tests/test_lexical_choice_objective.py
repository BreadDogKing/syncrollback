from types import SimpleNamespace

import pytest
import torch

from stage01 import lexical_choice_objective as objective
from stage01.lexical_choice_objective import lexical_choice_loss, observed_lexical_choice


def test_choice_requires_the_complete_rejected_prefix_in_the_native_draft():
    choice = observed_lexical_choice([1, 2, 3], [1, 4, 5], [1, 4, 5, 8], stop_token_ids={0})
    assert choice == ((1,), 2, 4)
    with pytest.raises(ValueError, match="complete rejected"):
        observed_lexical_choice([1, 2, 3], [1, 4, 5], [1, 4, 3], stop_token_ids={0})


@pytest.mark.parametrize("preferred,rejected", [([1, 2], [1, 2]), ([1, 2], [1]), ([1, 0], [1, 3])])
def test_choice_excludes_stop_tokens_and_ambiguous_prefixes(preferred, rejected):
    with pytest.raises(ValueError):
        observed_lexical_choice(preferred, rejected, rejected, stop_token_ids={0})


def test_loss_updates_only_the_two_competing_logit_entries():
    scores = torch.tensor([1000.0, 70.0, -3.0, 80.0, 1.0, 5.0], requires_grad=True)
    loss = lexical_choice_loss(scores, preferred=2, rejected=4)
    assert loss.item() == pytest.approx(torch.nn.functional.softplus(torch.tensor(4.0)).item())
    loss.backward()
    assert scores.grad[2].item() < 0 < scores.grad[4].item()
    assert scores.grad[[0, 1, 3, 5]].tolist() == [0.0] * 4


def test_lexical_forward_excludes_current_turn_closure_and_keeps_gradients(monkeypatch):
    from stage01 import train_multiturn_sft

    embeds = torch.tensor([[[1.0], [2.0], [4.0], [999.0]]], requires_grad=True)

    def build(_model, wav, turns, *, natural_end):
        assert len(wav) == 15360 and turns == [(15360, [8])] and not natural_end
        return embeds, torch.tensor([1, 2]), torch.tensor([8, 9])

    def llm(*, inputs_embeds, logits_to_keep, use_cache, return_dict):
        assert inputs_embeds.tolist() == [[[1.0], [2.0], [4.0]]]
        assert logits_to_keep == 1 and not use_cache and return_dict
        return SimpleNamespace(logits=inputs_embeds.sum(dim=1, keepdim=True).expand(-1, -1, 12))

    monkeypatch.setattr(train_multiturn_sft, "build_teacher_forced_input", build)
    model = SimpleNamespace(llm=llm, device=torch.device("cpu"), dtype=torch.float32, _im_end_id=9, _stop_token_ids={9})
    logits = objective.nonfinal_lexical_logits(model, range(15360), [(15360, [8])])
    logits[3].backward()
    assert embeds.grad.flatten().tolist() == [1.0, 1.0, 1.0, 0.0]
