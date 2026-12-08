"""Concord (Chen et al., "One by One, Continual Coordinating with Humans via Hyper-Teammate Identification", TMLR)
ported to the feed-forward PPO ego of `run_br`.

Reference implementation: github.com/chenf-ai/Concord, ``CRL_human_AI_overcooked/src/modules/agents/rnn_agent.py``
(classes ``Hypernet`` and ``Concord``) and ``src/learners/offpg_learner.py``.

What is kept from the reference:

- One learned embedding per teammate (``embed_hdim`` = 32). For every layer of the actor a separate hypernetwork chunk
  maps the embedding through two ELU layers of ``hyper_hdim`` = 20 units to that layer's weight and bias (linear output
  heads). All parameters are initialised uniform(+-1/sqrt(last dim)) as in ``Hypernet.reset_parameters``.
- Forgetting is prevented by regularising the hypernetwork *outputs*: after each teammate the generated parameters of
  every teammate seen so far are stored as targets (``keep_old_hypernet`` refreshes all of them from the current
  hypernetwork), and while training the next teammate the loss gets

      reg_beta * mean_{k old} || gen(e_k) - target_k ||^2        (MSE * numel = sum of squares, as in the reference)

  with ``reg_beta`` = 2.0 (``bash/train_CL_Concord.sh``). Old embeddings receive gradient from this term, as in the
  reference (``require_grad=True``).

Deviations:

- The generated actor is feed-forward, obs -> 64 -> 64 -> actions (ReLU), instead of the reference's
  obs -> 64 -> GRU(64) -> actions, because `train_ego` optimises feed-forward policies with time-shuffled PPO
  minibatches and every other baseline here is feed-forward. The middle layer takes the place of the GRU.
- The learner is PPO, not the reference's off-policy COMA actor-critic. The critic is an ordinary per-teammate MLP
  (task one-hot input, one value head per teammate); like the reference's separate critics it is only used for
  training and is not regularised.

``use_task_id=False`` gives a domain-incremental variant: every teammate uses embedding 0, and after each stage the
regulariser pins embedding 0's generated parameters to their values at the end of the previous stage (functional
regularisation of the single generated policy).
"""
from __future__ import annotations

import math

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.linen.initializers import constant, orthogonal

from experiments.model.mlp import choose_head

EMBED_HDIM = 32
HYPER_HDIM = 20
ACTOR_HIDDEN = 64


def _uniform_last_dim():
    """Reference init: uniform(-1/sqrt(shape[-1]), +1/sqrt(shape[-1])) for every tensor."""

    def init(key, shape, dtype=jnp.float32):
        s = 1.0 / math.sqrt(shape[-1])
        return jax.random.uniform(key, shape, dtype, -s, s)

    return init


def actor_shapes(obs_dim: int, action_dim: int, hidden: int = ACTOR_HIDDEN):
    """(name, weight shape (out, in), bias shape (out,)) of each generated actor layer."""
    return [("fc1", (hidden, obs_dim)), ("fc_mid", (hidden, hidden)), ("fc2", (action_dim, hidden))]


def generated_size(obs_dim: int, action_dim: int, hidden: int = ACTOR_HIDDEN) -> int:
    return sum(o * i + o for _, (o, i) in actor_shapes(obs_dim, action_dim, hidden))


def hyper_generate(hp, embed: jnp.ndarray, obs_dim: int, action_dim: int, hidden: int = ACTOR_HIDDEN):
    """Generated actor parameters for one embedding: dict layer -> (W (out, in), b (out,))."""
    out = {}
    for name, (o, i) in actor_shapes(obs_dim, action_dim, hidden):
        c = hp[name]
        a = jax.nn.elu(embed @ c["l1_w"].T + c["l1_b"])
        a = jax.nn.elu(a @ c["l2_w"].T + c["l2_b"])
        w = (a @ c["hw_w"].T + c["hw_b"]).reshape(o, i)
        b = a @ c["hb_w"].T + c["hb_b"]
        out[name] = (w, b)
    return out


def flatten_generated(gen) -> jnp.ndarray:
    return jnp.concatenate([jnp.concatenate([w.reshape(-1), b.reshape(-1)]) for w, b in gen.values()])


class ConcordActorCritic(nn.Module):
    """Hypernetwork actor + per-teammate MLP critic. Returns (pi, v, dormant_ratio) like `experiments.model.mlp.ActorCritic`."""
    action_dim: int
    num_tasks: int
    use_task_id: bool = True
    embed_hdim: int = EMBED_HDIM
    hyper_hdim: int = HYPER_HDIM
    actor_hidden: int = ACTOR_HIDDEN
    critic_hidden: int = 128
    critic_layers: int = 2
    activation: str = "relu"

    def hyper_params(self, obs_dim: int):
        init = _uniform_last_dim()
        hp = {}
        for name, (o, i) in actor_shapes(obs_dim, self.action_dim, self.actor_hidden):
            hp[name] = {
                "l1_w": self.param(f"{name}_l1_w", init, (self.hyper_hdim, self.embed_hdim)),
                "l1_b": self.param(f"{name}_l1_b", init, (self.hyper_hdim,)),
                "l2_w": self.param(f"{name}_l2_w", init, (self.hyper_hdim, self.hyper_hdim)),
                "l2_b": self.param(f"{name}_l2_b", init, (self.hyper_hdim,)),
                "hw_w": self.param(f"{name}_hw_w", init, (o * i, self.hyper_hdim)),
                "hw_b": self.param(f"{name}_hw_b", init, (o * i,)),
                "hb_w": self.param(f"{name}_hb_w", init, (o, self.hyper_hdim)),
                "hb_b": self.param(f"{name}_hb_b", init, (o,)),
            }
        return hp

    @nn.compact
    def __call__(self, x, *, env_idx=0, embedding=None):
        obs_dim = x.shape[-1]
        embeds = self.param("embed", _uniform_last_dim(), (self.num_tasks, self.embed_hdim))
        hp = self.hyper_params(obs_dim)
        idx = jnp.asarray(env_idx, jnp.int32) if self.use_task_id else jnp.int32(0)
        e = jnp.take(embeds, idx, axis=0) if embedding is None else embedding
        gen = hyper_generate(hp, e, obs_dim, self.action_dim, self.actor_hidden)
        h = x
        for name in ("fc1", "fc_mid"):
            w, b = gen[name]
            h = nn.relu(h @ w.T + b)
        w, b = gen["fc2"]
        logits = h @ w.T + b
        pi = distrax.Categorical(logits=logits)

        # critic: per-teammate MLP (training only)
        act = nn.relu if self.activation == "relu" else nn.tanh
        c = x
        if self.use_task_id:
            ids = jnp.full((*x.shape[:-1],), idx)
            c = jnp.concatenate([c, jax.nn.one_hot(ids, self.num_tasks)], axis=-1)
        for i in range(self.critic_layers):
            c = act(nn.Dense(self.critic_hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                             name=f"critic_Dense_{i + 1}")(c))
            c = nn.LayerNorm(epsilon=1e-6, name=f"critic_LayerNorm_{i + 1}")(c)
        heads = self.num_tasks if self.use_task_id else 1
        all_v = nn.Dense(heads, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="critic_Dense_head")(c)
        v = choose_head(all_v, heads, idx) if self.use_task_id else all_v
        return pi, jnp.squeeze(v, -1), jnp.float32(0.0)


@struct.dataclass
class ConcordState:
    targets: jnp.ndarray  # (num_tasks, P) generated actor parameters at the last stage end
    valid: jnp.ndarray  # (num_tasks,) 1 for teammates whose target is set (seen in an earlier stage)


class Concord:
    """CL method object used by `train_ego` (penalty inside the loss) and `train_br` (stage-end update)."""
    name = "concord"

    def __init__(self, obs_dim: int, action_dim: int, num_tasks: int, use_task_id: bool,
                 actor_hidden: int = ACTOR_HIDDEN):
        self.actor_hidden = int(actor_hidden)
        self.configure(obs_dim, action_dim, num_tasks, use_task_id)

    def configure(self, obs_dim: int, action_dim: int, num_tasks: int, use_task_id: bool):
        self.obs_dim, self.action_dim, self.num_tasks = int(obs_dim), int(action_dim), int(num_tasks)
        self.use_task_id = bool(use_task_id)

    def _hp(self, params):
        p = params["params"]
        names = [n for n, _ in actor_shapes(self.obs_dim, self.action_dim, self.actor_hidden)]
        keys = ("l1_w", "l1_b", "l2_w", "l2_b", "hw_w", "hw_b", "hb_w", "hb_b")
        return {n: {k: p[f"{n}_{k}"] for k in keys} for n in names}, p["embed"]

    def generate_all(self, params) -> jnp.ndarray:
        hp, embeds = self._hp(params)
        return jax.vmap(lambda e: flatten_generated(
            hyper_generate(hp, e, self.obs_dim, self.action_dim, self.actor_hidden)))(embeds)

    def init_state(self, params) -> ConcordState:
        n = self.num_tasks
        return ConcordState(targets=jnp.zeros((n, generated_size(self.obs_dim, self.action_dim, self.actor_hidden))),
                            valid=jnp.zeros((n,), jnp.float32))

    def penalty(self, params, cl_state: ConcordState, coef) -> jnp.ndarray:
        gen = self.generate_all(params)
        sq = jnp.sum((gen - jax.lax.stop_gradient(cl_state.targets)) ** 2, axis=-1)
        n_old = jnp.sum(cl_state.valid)
        return coef * jnp.sum(sq * cl_state.valid) / jnp.maximum(n_old, 1.0)

    def update_stage(self, cl_state: ConcordState, params, stage_idx: int) -> ConcordState:
        """End of a stage: every teammate up to this one becomes 'old'; all targets are refreshed (keep_old_hypernet)."""
        idx = int(stage_idx) if self.use_task_id else 0
        valid = cl_state.valid.at[idx].set(1.0)
        return ConcordState(targets=jax.lax.stop_gradient(self.generate_all(params)), valid=valid)
