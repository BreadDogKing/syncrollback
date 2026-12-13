from types import SimpleNamespace

from benchmark import last_logit_only


def test_projection_scope_restores_forward_and_preserves_cache_arguments():
    observed = []

    def forward(**kwargs):
        observed.append(kwargs)
        return object()

    model = SimpleNamespace(forward=forward)
    past = object()
    with last_logit_only(model):
        model.forward(inputs_embeds="audio", past_key_values=past, use_cache=True)
    assert observed == [{"inputs_embeds": "audio", "past_key_values": past, "use_cache": True, "logits_to_keep": 1}]
    assert model.forward is forward
