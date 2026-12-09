"""PPO learners for the qh scheduling environment, at the two ends of the coordination-rate curve.

* MAPPO        — 0-bit: each AP has its own actor that sees only its local observation
                 (no inter-AP messages at execution time). A centralized critic sees the
                 concatenated observations during training only (CTDE).
* CentralPPO   — ∞-bit: one actor sees every AP's observation and picks the joint action
                 autoregressively (AP i conditions on the choices of APs < i), so it can
                 select a joint transmission set deterministically. This is the learned
                 counterpart of the genie oracle and separates "missing information" from
                 "failed learning" when 0-bit MAPPO falls short.

The STA head has K + 1 outputs when the env allows muting; index K is "mute". The MCS
log-probability is dropped for muted slots because the MCS choice has no effect there.

`ClockObs` appends a one-hot slot phase (step mod period) to every AP's observation. APs
share a TSF timer in Wi-Fi, so this is a 0-bit common time reference, not a message.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


def _mlp(in_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim), nn.Tanh())


class Actor(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, n_sta_actions: int, n_mcs: int):
        super().__init__()
        self.body = _mlp(obs_dim, hidden_dim)
        self.sta = nn.Linear(hidden_dim, n_sta_actions)
        self.mcs = nn.Linear(hidden_dim, n_mcs)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        return self.sta(h), self.mcs(h)


@dataclass
class Rollout:
    obs: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    log_probs: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    values: list = field(default_factory=list)
    dones: list = field(default_factory=list)
    teacher: list = field(default_factory=list)  # optional teacher actions (same layout as actions)


class _PPOBase:
    """Shared PPO machinery. Subclasses provide the actor parameters, `_sample` and `_evaluate`."""

    def __init__(self, obs_dim: int, n_aps: int, k_stas: int, valid_sta_counts: list[int], *,
                 allow_mute: bool = True, n_mcs: int = 16, hidden_dim: int = 128, lr: float = 3e-4,
                 gamma: float = 0.99, gae_lambda: float = 0.95, clip: float = 0.2, epochs: int = 4,
                 minibatches: int = 4, entropy_coef: float = 0.01, seed: int = 0, device: str = "cpu",
                 entropy_floor: float = 0.0, teacher_coef: float = 0.0, teacher_decay: float = 0.5,
                 mask_empty: bool = False, ppo_coef: float = 1.0):
        torch.manual_seed(seed)
        # ppo_coef: weight of the PPO actor loss and entropy bonus (0 = imitation only, the critic still trains).
        self.ppo_coef = ppo_coef
        self.n_aps, self.k_stas, self.n_mcs = n_aps, k_stas, n_mcs
        self.allow_mute = allow_mute
        self.gamma, self.gae_lambda, self.clip = gamma, gae_lambda, clip
        self.epochs, self.minibatches = epochs, minibatches
        self.entropy_coef = self.entropy_coef_start = entropy_coef
        # entropy_floor: the entropy bonus decays linearly but never below entropy_floor * start.
        self.entropy_floor = entropy_floor
        # teacher_coef: weight of the imitation term -log pi(teacher action | o) in the PPO loss;
        # it decays linearly to 0 over the first teacher_decay fraction of training.
        self.teacher_coef = self.teacher_coef_start = teacher_coef
        self.teacher_decay = teacher_decay
        self.lr_start = lr
        self.device = torch.device(device)
        self.n_sta_actions = k_stas + 1 if allow_mute else k_stas

        # Invalid (padding) STAs are masked; mute stays available.
        mask = torch.zeros(n_aps, self.n_sta_actions, dtype=torch.bool)
        for i, n_valid in enumerate(valid_sta_counts):
            mask[i, min(n_valid, k_stas):k_stas] = True
        self.sta_mask = mask.to(self.device)
        # mask_empty: also mask STAs whose observed queue (the first k_stas observation entries) is empty.
        self.mask_empty = mask_empty

        self._build_actor(obs_dim, hidden_dim)
        self.critic = nn.Sequential(_mlp(obs_dim * n_aps, hidden_dim), nn.Linear(hidden_dim, 1)).to(self.device)
        self.params = list(self._actor_parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=lr)

    def _mask(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, n_aps, obs_dim) -> (B, n_aps, n_sta_actions) STA actions that are not allowed."""
        mask = self.sta_mask.expand(len(obs), -1, -1)
        if self.mask_empty:
            empty = torch.zeros_like(mask)
            empty[..., :self.k_stas] = obs[..., :self.k_stas] <= 0
            mask = mask | empty
        return mask

    def _transmits(self, sta: torch.Tensor) -> torch.Tensor:
        return (sta != self.k_stas).float() if self.allow_mute else torch.ones_like(sta, dtype=torch.float32)

    def set_progress(self, frac: float) -> None:
        """Linear annealing of the learning rate and entropy bonus over training (frac in [0, 1])."""
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr_start * max(1.0 - frac, 0.05)
        self.entropy_coef = self.entropy_coef_start * max(1.0 - frac, self.entropy_floor)
        decay = max(self.teacher_decay, 1e-9)
        self.teacher_coef = self.teacher_coef_start * max(1.0 - frac / decay, 0.0)

    def _teacher_actions(self, teacher: list, n: int) -> torch.Tensor:
        """Teacher actions as (n, n_aps, 2); MCS labels are clipped to the learner's MCS head."""
        t = torch.as_tensor(np.asarray(teacher).reshape(n, self.n_aps, 2), dtype=torch.long, device=self.device)
        t[..., 1] = t[..., 1].clamp(max=self.n_mcs - 1)
        return t

    def imitation_loss(self, obs: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        """Mean negative log-likelihood of the teacher's joint action (teacher-forced for CentralPPO)."""
        log_probs, _ = self._evaluate(obs, teacher)
        return -log_probs.mean()

    def pretrain(self, obs: np.ndarray, teacher: np.ndarray, returns: np.ndarray | None = None,
                 epochs: int = 20, batch_size: int = 256) -> list[float]:
        """Behavior cloning on teacher-labelled states; optionally fits the critic to `returns`.

        Returns the imitation loss of every epoch (mean over minibatches)."""
        n = len(obs)
        obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        teacher_t = self._teacher_actions(teacher, n)
        returns_t = None if returns is None else torch.as_tensor(np.asarray(returns), dtype=torch.float32,
                                                                 device=self.device)
        history = []
        for _ in range(epochs):
            losses = []
            for idx in torch.randperm(n, device=self.device).split(batch_size):
                loss = self.imitation_loss(obs_t[idx], teacher_t[idx])
                losses.append(loss.item())
                if returns_t is not None:
                    value = self.critic(obs_t[idx].reshape(len(idx), -1)).squeeze(-1)
                    loss = loss + 0.5 * (value - returns_t[idx]).pow(2).mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                self.optimizer.step()
            history.append(float(np.mean(losses)))
        return history

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, float, float]:
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        actions, log_prob = self._sample(o, deterministic)  # (1, n_aps, 2), (1,)
        value = self.critic(o.reshape(1, -1)).squeeze()
        return actions[0].reshape(-1).cpu().numpy().astype(np.int32), float(log_prob), float(value)

    def update(self, rollouts: list[Rollout]) -> dict[str, float]:
        obs, actions, old_log_probs, advs, returns, teacher = [], [], [], [], [], []
        use_teacher = self.teacher_coef > 0 and all(len(r.teacher) == len(r.obs) for r in rollouts)
        for rollout in rollouts:
            rewards = np.asarray(rollout.rewards, dtype=np.float32)
            values = np.asarray(rollout.values + [0.0], dtype=np.float32)
            dones = np.asarray(rollout.dones, dtype=np.float32)
            adv, gae = np.zeros_like(rewards), 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
                gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
                adv[t] = gae
            obs.extend(rollout.obs); actions.extend(rollout.actions); old_log_probs.extend(rollout.log_probs)
            advs.append(adv); returns.append(adv + values[:-1])
            if use_teacher:
                teacher.extend(rollout.teacher)

        n = len(obs)
        obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.asarray(actions).reshape(n, self.n_aps, 2), dtype=torch.long, device=self.device)
        old_log_probs = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(np.concatenate(advs), device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        returns_t = torch.as_tensor(np.concatenate(returns), device=self.device)
        teacher_t = self._teacher_actions(teacher, n) if use_teacher else None
        imitation = torch.zeros(())

        for _ in range(self.epochs):
            for idx in torch.randperm(n, device=self.device).chunk(self.minibatches):
                log_probs, entropy = self._evaluate(obs[idx], actions[idx])
                ratio = torch.exp(log_probs - old_log_probs[idx])
                clipped = torch.clamp(ratio, 1 - self.clip, 1 + self.clip)
                actor_loss = -torch.min(ratio * adv_t[idx], clipped * adv_t[idx]).mean()
                critic_loss = (self.critic(obs[idx].reshape(len(idx), -1)).squeeze(-1) - returns_t[idx]).pow(2).mean()
                loss = self.ppo_coef * (actor_loss - self.entropy_coef * entropy.mean()) + 0.5 * critic_loss
                if teacher_t is not None:
                    imitation = self.imitation_loss(obs[idx], teacher_t[idx])
                    loss = loss + self.teacher_coef * imitation
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                self.optimizer.step()
        return {"actor_loss": actor_loss.item(), "critic_loss": critic_loss.item(), "entropy": entropy.mean().item(),
                "imitation_loss": float(imitation.detach())}


class MAPPO(_PPOBase):
    """0-bit: independent local actors, centralized critic."""

    def _build_actor(self, obs_dim: int, hidden_dim: int) -> None:
        self.actors = nn.ModuleList([Actor(obs_dim, hidden_dim, self.n_sta_actions, self.n_mcs)
                                     for _ in range(self.n_aps)]).to(self.device)

    def _actor_parameters(self):
        return self.actors.parameters()

    def _dists(self, obs: torch.Tensor):
        """obs: (B, n_aps, obs_dim) -> per-AP categorical distributions, each batched over B."""
        sta_logits, mcs_logits = zip(*(actor(obs[:, i]) for i, actor in enumerate(self.actors)))
        sta_logits = torch.stack(sta_logits, dim=1).masked_fill(self._mask(obs), -1e9)
        mcs_logits = torch.stack(mcs_logits, dim=1)
        return torch.distributions.Categorical(logits=sta_logits), torch.distributions.Categorical(logits=mcs_logits)

    def _evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        sta_dist, mcs_dist = self._dists(obs)
        sta, mcs = actions[..., 0], actions[..., 1]
        transmits = self._transmits(sta)
        log_prob = sta_dist.log_prob(sta) + transmits * mcs_dist.log_prob(mcs)
        entropy = sta_dist.entropy() + transmits * mcs_dist.entropy()
        return log_prob.sum(-1), entropy.sum(-1)

    def _sample(self, obs: torch.Tensor, deterministic: bool):
        sta_dist, mcs_dist = self._dists(obs)
        if deterministic:
            sta, mcs = sta_dist.probs.argmax(-1), mcs_dist.probs.argmax(-1)
        else:
            sta, mcs = sta_dist.sample(), mcs_dist.sample()
        actions = torch.stack([sta, mcs], dim=-1)
        return actions, self._evaluate(obs, actions)[0]


class SharedMAPPO(MAPPO):
    """0-bit with parameter sharing: one local actor applied to every agent in a single batched pass (paper3,
    where each pair of a cell and a subband is an agent and the subband indicator in the observation tells the
    agents apart). Same distributions and update as MAPPO; only the actor parameters are shared."""

    def _build_actor(self, obs_dim: int, hidden_dim: int) -> None:
        self.actor = Actor(obs_dim, hidden_dim, self.n_sta_actions, self.n_mcs).to(self.device)

    def _actor_parameters(self):
        return self.actor.parameters()

    def _dists(self, obs: torch.Tensor):
        sta_logits, mcs_logits = self.actor(obs)                               # (B, n_aps, .)
        sta_logits = sta_logits.masked_fill(self._mask(obs), -1e9)
        return torch.distributions.Categorical(logits=sta_logits), torch.distributions.Categorical(logits=mcs_logits)


class MessageMAPPO(MAPPO):
    """b-bit: local actors plus one round of discrete messages per slot.

    Before acting, AP i sends a message m_i in {0, ..., 2^b - 1} computed from its own observation o_i,
    and every AP's actor sees o_i together with the one-hot messages of all other APs. The message is the
    argmax of a learned encoder (forward) with the softmax gradient passed straight through (backward),
    so the joint policy stays a deterministic function of o for the message and a categorical one for
    the action. msg_bits = 0 is MAPPO. The centralized critic is unchanged.
    """

    def __init__(self, *args, msg_bits: int = 1, msg_teacher_coef: float = 0.0, **kwargs):
        self.msg_bits = msg_bits
        self.n_msgs = 2 ** msg_bits
        # msg_teacher_coef > 0: during imitation, AP i's message is also trained to announce the teacher's
        # action for AP i itself (an "intention" message: symbol 0 = silent, k + 1 = STA k, clipped to
        # the alphabet). It shares the imitation weight and its decay.
        self.msg_teacher_coef = msg_teacher_coef
        super().__init__(*args, **kwargs)

    def _build_actor(self, obs_dim: int, hidden_dim: int) -> None:
        in_dim = obs_dim + (self.n_aps - 1) * self.n_msgs
        self.actors = nn.ModuleList([Actor(in_dim, hidden_dim, self.n_sta_actions, self.n_mcs)
                                     for _ in range(self.n_aps)]).to(self.device)
        self.encoders = nn.ModuleList([nn.Sequential(_mlp(obs_dim, hidden_dim), nn.Linear(hidden_dim, self.n_msgs))
                                       for _ in range(self.n_aps)]).to(self.device)

    def _actor_parameters(self):
        return list(self.actors.parameters()) + list(self.encoders.parameters())

    def message_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.stack([enc(obs[:, i]) for i, enc in enumerate(self.encoders)], dim=1)

    def intention_targets(self, teacher: torch.Tensor) -> torch.Tensor:
        """Teacher actions (B, n_aps, 2) -> message symbols: 0 = silent, k + 1 = STA k (clipped)."""
        sta = teacher[..., 0]
        symbol = torch.where(sta == self.k_stas, torch.zeros_like(sta), sta + 1)
        return symbol.clamp(max=self.n_msgs - 1)

    def imitation_loss(self, obs: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        loss = super().imitation_loss(obs, teacher)
        if self.msg_teacher_coef > 0:
            logits = self.message_logits(obs)
            ce = nn.functional.cross_entropy(logits.reshape(-1, self.n_msgs),
                                             self.intention_targets(teacher).reshape(-1))
            loss = loss + self.msg_teacher_coef * ce * self.n_aps
        return loss

    def messages(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, n_aps, obs_dim) -> straight-through one-hot messages (B, n_aps, 2^b)."""
        logits = self.message_logits(obs)
        soft = torch.softmax(logits, dim=-1)
        hard = nn.functional.one_hot(soft.argmax(-1), self.n_msgs).float()
        return hard + soft - soft.detach()

    def _dists(self, obs: torch.Tensor):
        msgs = self.messages(obs)
        inputs = []
        for i in range(self.n_aps):
            others = torch.cat([msgs[:, j] for j in range(self.n_aps) if j != i], dim=-1)
            inputs.append(torch.cat([obs[:, i], others], dim=-1))
        sta_logits, mcs_logits = zip(*(actor(inputs[i]) for i, actor in enumerate(self.actors)))
        sta_logits = torch.stack(sta_logits, dim=1).masked_fill(self._mask(obs), -1e9)
        mcs_logits = torch.stack(mcs_logits, dim=1)
        return torch.distributions.Categorical(logits=sta_logits), torch.distributions.Categorical(logits=mcs_logits)


class CentralPPO(_PPOBase):
    """∞-bit: one autoregressive actor over the joint action, conditioned on all observations."""

    def _build_actor(self, obs_dim: int, hidden_dim: int) -> None:
        prev_dim = self.n_aps * (self.n_sta_actions + self.n_mcs)  # one-hot choices of earlier APs
        self.trunk = _mlp(obs_dim * self.n_aps, hidden_dim).to(self.device)
        self.heads = nn.ModuleList([Actor(hidden_dim + prev_dim + self.n_aps, hidden_dim, self.n_sta_actions, self.n_mcs)
                                    for _ in range(self.n_aps)]).to(self.device)

    def _actor_parameters(self):
        return list(self.trunk.parameters()) + list(self.heads.parameters())

    def _step_dists(self, h: torch.Tensor, prev: torch.Tensor, i: int):
        ap_id = torch.zeros(len(h), self.n_aps, device=self.device)
        ap_id[:, i] = 1.0
        sta_logits, mcs_logits = self.heads[i](torch.cat([h, prev, ap_id], dim=-1))
        sta_logits = sta_logits.masked_fill(self._mask_cur[:, i], -1e9)
        return torch.distributions.Categorical(logits=sta_logits), torch.distributions.Categorical(logits=mcs_logits)

    def _write_prev(self, prev: torch.Tensor, i: int, sta: torch.Tensor, mcs: torch.Tensor) -> torch.Tensor:
        width = self.n_sta_actions + self.n_mcs
        prev = prev.clone()
        prev[:, i * width:i * width + self.n_sta_actions] = nn.functional.one_hot(sta, self.n_sta_actions).float()
        prev[:, i * width + self.n_sta_actions:(i + 1) * width] = nn.functional.one_hot(mcs, self.n_mcs).float()
        return prev

    def _rollout(self, obs: torch.Tensor, actions: torch.Tensor | None, deterministic: bool = False):
        """Sample (actions=None) or teacher-force stored actions; returns actions, log-prob, entropy."""
        self._mask_cur = self._mask(obs)
        h = self.trunk(obs.reshape(len(obs), -1))
        prev = torch.zeros(len(obs), self.n_aps * (self.n_sta_actions + self.n_mcs), device=self.device)
        chosen, log_prob, entropy = [], 0.0, 0.0
        for i in range(self.n_aps):
            sta_dist, mcs_dist = self._step_dists(h, prev, i)
            if actions is not None:
                sta, mcs = actions[:, i, 0], actions[:, i, 1]
            elif deterministic:
                sta, mcs = sta_dist.probs.argmax(-1), mcs_dist.probs.argmax(-1)
            else:
                sta, mcs = sta_dist.sample(), mcs_dist.sample()
            transmits = self._transmits(sta)
            log_prob = log_prob + sta_dist.log_prob(sta) + transmits * mcs_dist.log_prob(mcs)
            entropy = entropy + sta_dist.entropy() + transmits * mcs_dist.entropy()
            prev = self._write_prev(prev, i, sta, mcs)
            chosen.append(torch.stack([sta, mcs], dim=-1))
        return torch.stack(chosen, dim=1), log_prob, entropy

    def _evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        _, log_prob, entropy = self._rollout(obs, actions)
        return log_prob, entropy

    def _sample(self, obs: torch.Tensor, deterministic: bool):
        actions, log_prob, _ = self._rollout(obs, None, deterministic)
        return actions, log_prob


class ClockObs:
    """Env wrapper that appends a one-hot slot phase (step mod period) to each AP's observation."""

    def __init__(self, env, period: int):
        self.env, self.period = env, period

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        phase = np.zeros((obs.shape[0], self.period), dtype=np.float32)
        phase[:, self.env._step % self.period] = 1.0
        return np.concatenate([obs, phase], axis=1)

    @property
    def obs_dim(self) -> int:
        return self.env.observation_space.shape[-1] + self.period

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._augment(obs), info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        return self._augment(obs), reward, done, truncated, info


def collect_teacher_data(env, teacher, episodes: int, reward_scale: float = 1.0, gamma: float = 0.99,
                         seed: int = 0) -> dict:
    """Runs the teacher policy and records (obs, teacher action, discounted return) for behavior cloning.

    `teacher(env)` returns the flat joint action for the env's current state. Episode seeds start at
    seed * 100_000 + 50_000, apart from the PPO training seeds of `train_mappo`."""
    obs_all, act_all, ret_all, totals = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 100_000 + 50_000 + ep)
        if hasattr(teacher, "reset"):
            teacher.reset()
        done, rewards, total = False, [], 0.0
        while not done:
            action = np.asarray(teacher(env), dtype=np.int32)
            obs_all.append(obs); act_all.append(action)
            obs, _, done, _, info = env.step(action)
            rewards.append(info["system_throughput"] * reward_scale)
            total += info["system_throughput"]
        ret, returns = 0.0, []
        for r in reversed(rewards):
            ret = r + gamma * ret
            returns.append(ret)
        ret_all.extend(reversed(returns))
        totals.append(total)
    return {"obs": np.asarray(obs_all, dtype=np.float32), "actions": np.asarray(act_all),
            "returns": np.asarray(ret_all, dtype=np.float32), "throughput": totals}


def train_mappo(env, learner: _PPOBase, episodes: int, reward_scale: float = 1.0, seed: int = 0,
                reward_fn: str = "throughput", episodes_per_update: int = 1, teacher=None) -> list[float]:
    """Collects `episodes_per_update` on-policy episodes per PPO update. Returns per-episode throughput.

    With `teacher(env)` given and `learner.teacher_coef > 0`, every visited state is labelled with the
    teacher's action (DAgger-style: states come from the learner) for the imitation term of the update."""
    history, batch = [], []
    for ep in range(episodes):
        learner.set_progress(ep / max(episodes, 1))
        obs, _ = env.reset(seed=seed * 100_000 + ep)
        if teacher is not None and hasattr(teacher, "reset"):
            teacher.reset()
        rollout = Rollout()
        done, total = False, 0.0
        label = teacher is not None and learner.teacher_coef > 0
        while not done:
            if label:
                rollout.teacher.append(np.asarray(teacher(env), dtype=np.int32))
            action, log_prob, value = learner.act(obs)
            next_obs, env_reward, done, _, info = env.step(action)
            reward = info["system_throughput"] if reward_fn == "throughput" else env_reward
            rollout.obs.append(obs); rollout.actions.append(action); rollout.log_probs.append(log_prob)
            rollout.rewards.append(reward * reward_scale); rollout.values.append(value); rollout.dones.append(float(done))
            total += info["system_throughput"]
            obs = next_obs
        batch.append(rollout)
        history.append(total)
        if len(batch) == episodes_per_update or ep == episodes - 1:
            learner.update(batch)
            batch = []
    return history


class SharedCentralPPO(CentralPPO):
    """∞-bit with parameter sharing (paper3): the autoregressive actor of CentralPPO, but one head shared by all
    agents, which receives the agent's own observation next to the embedding of the joint observation, the
    choices of the earlier agents, and the agent index. CentralPPO must extract the observation of agent i from a
    128-unit embedding of all 12 x 13 inputs with a separate head per agent, which learns slowly when the agents
    are many; the shared head with the own observation learns the per-agent part once, as SharedMAPPO does."""

    def _build_actor(self, obs_dim: int, hidden_dim: int) -> None:
        prev_dim = self.n_aps * (self.n_sta_actions + self.n_mcs)
        self.trunk = _mlp(obs_dim * self.n_aps, hidden_dim).to(self.device)
        self.head = Actor(hidden_dim + obs_dim + prev_dim + self.n_aps, hidden_dim, self.n_sta_actions,
                          self.n_mcs).to(self.device)
        self._obs = None

    def _actor_parameters(self):
        return list(self.trunk.parameters()) + list(self.head.parameters())

    def _step_dists(self, h: torch.Tensor, prev: torch.Tensor, i: int):
        ap_id = torch.zeros(len(h), self.n_aps, device=self.device)
        ap_id[:, i] = 1.0
        sta_logits, mcs_logits = self.head(torch.cat([h, self._obs[:, i], prev, ap_id], dim=-1))
        sta_logits = sta_logits.masked_fill(self._mask_cur[:, i], -1e9)
        return torch.distributions.Categorical(logits=sta_logits), torch.distributions.Categorical(logits=mcs_logits)

    def _rollout(self, obs: torch.Tensor, actions: torch.Tensor | None, deterministic: bool = False):
        self._obs = obs
        try:
            return super()._rollout(obs, actions, deterministic)
        finally:
            self._obs = None
