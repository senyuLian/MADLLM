import pytest
import torch

from plm_special.models.rl_policy import OfflineRLPolicy


def test_pre_rs_can_be_disabled_without_changing_dataset():
    class DummyEncoder(torch.nn.Module):
        def forward(self, x):
            return [x[:, :, index:index + 1] for index in range(9)]

    class DummyPLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.bfloat16))

        def forward(self, inputs_embeds, **_kwargs):
            assert inputs_embeds.dtype == self.anchor.dtype
            return {'last_hidden_state': inputs_embeds}

    model = OfflineRLPolicy(
        state_feature_dim=1,
        bitrate_levels=2,
        state_encoder=DummyEncoder(),
        plm=DummyPLM(),
        plm_embed_size=4,
        max_length=4,
        max_ep_len=3,
        device='cpu',
        use_pre_r=False,
    )

    agent_ids = torch.zeros(1, 1, 1)
    pre_rs = torch.ones(1, 1, 1)
    states = torch.zeros(1, 1, 9)
    actions = torch.zeros(1, 1, 1)
    returns = torch.zeros(1, 1, 1)
    timesteps = torch.zeros(1, 1, dtype=torch.int64)

    out = model(agent_ids, pre_rs, states, actions, returns, timesteps)
    assert out.shape == (1, 1, 2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA devices')
def test_action_head_accepts_model_parallel_output():
    class DummyEncoder(torch.nn.Module):
        def forward(self, x):
            return [x[:, :, index:index + 1] for index in range(9)]

    class DummyPLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros((), device='cuda:1'))

        def forward(self, inputs_embeds, **_kwargs):
            assert inputs_embeds.dtype == self.anchor.dtype
            batch, seq_len, hidden_size = inputs_embeds.shape
            return {
                'last_hidden_state': torch.zeros(
                    batch, seq_len, hidden_size, device='cuda:1'
                )
            }

    model = OfflineRLPolicy(
        state_feature_dim=1,
        bitrate_levels=2,
        state_encoder=DummyEncoder().to('cuda:0'),
        plm=DummyPLM(),
        plm_embed_size=4,
        max_length=4,
        max_ep_len=3,
        device='cuda:0',
        device_out='cuda:0',
        use_pre_r=False,
    )

    out = model(
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 9),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, dtype=torch.int64),
    )

    assert out.device == torch.device('cuda:0')
    assert out.shape == (1, 1, 2)

    action = model.sample(
        agent_id=0,
        pre_r=0.0,
        state=torch.zeros(1, 1, 9),
        target_return=0.0,
        timestep=0,
        forced_action=1,
    )
    assert action == 1
