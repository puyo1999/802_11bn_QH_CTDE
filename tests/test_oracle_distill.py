"""Causal oracle, PPO diagnostics (entropy floor) and oracle-teacher distillation."""
import numpy as np
import pytest

from src.training.baseline_policies import BaselinePolicy
from src.training.oracle_policy import exact_oracle_actions
from tests.test_mapc_oracle import make


def _run(env, act, seed=7):
    env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        _, _, done, _, info = env.step(act(env))
        total += info["system_throughput"]
    return total


def test_causal_oracle_ignores_current_arrivals():
    env = make("T3", load=1.0)
    env.reset(seed=2)
    empty = env.queues() == 0
    actions = exact_oracle_actions(env, causal=True).reshape(env.n_aps, 2)
    for i, (sta, _) in enumerate(actions):
        if sta != env.mute_index:
            assert not empty[i, sta], "causal oracle must not target a STA whose pre-arrival queue is empty"


@pytest.mark.parametrize("topo_id", ["T3", "T6"])
def test_causal_oracle_is_close_to_genie_oracle(topo_id):
    # Both maximize each slot greedily, so the genie oracle is not an episode upper bound and the
    # causal oracle can exceed it on a given arrival sequence (T3, seed 7: 521 vs 515 packets).
    genie = _run(make(topo_id, load=5.0), BaselinePolicy("exact_oracle").act)
    causal = _run(make(topo_id, load=5.0), BaselinePolicy("causal_oracle").act)
    assert causal > 0.9 * genie


def test_entropy_floor_and_teacher_decay():
    pytest.importorskip("torch")
    from src.agents.mappo import MAPPO

    env = make("T6", steps=4)
    agent = MAPPO(env.obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, hidden_dim=8,
                  entropy_coef=0.01, entropy_floor=0.2, teacher_coef=1.0, teacher_decay=0.5)
    agent.set_progress(1.0)
    assert agent.entropy_coef == pytest.approx(0.002) and agent.teacher_coef == 0.0
    agent.set_progress(0.25)
    assert agent.teacher_coef == pytest.approx(0.5)


@pytest.mark.parametrize("learner", ["MAPPO", "CentralPPO"])
def test_behavior_cloning_fits_teacher(learner):
    pytest.importorskip("torch")
    from src.agents import mappo
    from src.envs.mcs_control import GenieMCS

    env = GenieMCS(make("T3", load=5.0, steps=100))
    agent = getattr(mappo, learner)(env.obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts,
                                    n_mcs=1, hidden_dim=64, lr=1e-3)
    teacher = lambda e: exact_oracle_actions(e, causal=True)
    data = mappo.collect_teacher_data(env, teacher, episodes=2, gamma=0.5)
    assert len(data["obs"]) == len(data["actions"]) == len(data["returns"]) == 200
    losses = agent.pretrain(data["obs"], data["actions"], data["returns"], epochs=40, batch_size=50)
    assert losses[-1] < 0.9 * losses[0]


def test_train_with_teacher_records_labels_and_imitation_loss():
    pytest.importorskip("torch")
    from src.agents import mappo

    env = make("T6", steps=6)
    agent = mappo.CentralPPO(env.obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, hidden_dim=8,
                             teacher_coef=1.0, teacher_decay=1.0)
    seen = []
    original = agent.update

    def spy(batch):
        seen.append(all(len(r.teacher) == len(r.obs) for r in batch))
        stats = original(batch)
        seen.append(stats["imitation_loss"] > 0)
        return stats

    agent.update = spy
    mappo.train_mappo(env, agent, episodes=2, episodes_per_update=2,
                      teacher=lambda e: exact_oracle_actions(e, causal=True))
    assert seen == [True, True]


def test_message_mappo_messages_reach_other_aps_only():
    torch = pytest.importorskip("torch")
    from src.agents import mappo

    env = make("T6", steps=6)
    agent = mappo.MessageMAPPO(env.obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, hidden_dim=8, msg_bits=2)
    obs = torch.zeros(3, env.n_aps, env.obs_dim)
    msgs = agent.messages(obs)
    assert msgs.shape == (3, env.n_aps, 4)
    assert torch.allclose(msgs.sum(-1), torch.ones(3, env.n_aps))
    assert agent.actors[0].body[0].in_features == env.obs_dim + (env.n_aps - 1) * 4
    # Gradients reach the encoders through the straight-through messages.
    loss = agent.imitation_loss(torch.randn(3, env.n_aps, env.obs_dim),
                                torch.zeros(3, env.n_aps, 2, dtype=torch.long))
    loss.backward()
    assert agent.encoders[0][1].weight.grad.abs().sum() > 0
    assert len(mappo.train_mappo(env, agent, episodes=2, episodes_per_update=2)) == 2


def test_intention_message_targets_and_loss():
    torch = pytest.importorskip("torch")
    from src.agents import mappo

    env = make("T5", steps=4)
    agent = mappo.MessageMAPPO(env.obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, hidden_dim=8,
                               msg_bits=1, msg_teacher_coef=1.0)
    teacher = torch.tensor([[[env.k_stas, 0], [0, 0], [0, 0], [env.k_stas, 0]]])
    assert agent.intention_targets(teacher).tolist() == [[0, 1, 1, 0]]
    obs = torch.randn(1, env.n_aps, env.obs_dim)
    base = mappo.MAPPO.imitation_loss(agent, obs, teacher)
    assert torch.isfinite(base) and agent.imitation_loss(obs, teacher) > base


@pytest.mark.parametrize("learner", ["MAPPO", "CentralPPO", "MessageMAPPO"])
def test_mask_empty_never_targets_empty_queues(learner):
    torch = pytest.importorskip("torch")
    from src.agents import mappo

    env = make("T5", load=0.25, steps=10)
    agent = getattr(mappo, learner)(env.obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, hidden_dim=8,
                                    mask_empty=True)
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        action, _, _ = agent.act(obs)
        for i in range(env.n_aps):
            sta = action[2 * i]
            assert sta == env.mute_index or obs[i, sta] > 0
        obs, *_ = env.step(action)
