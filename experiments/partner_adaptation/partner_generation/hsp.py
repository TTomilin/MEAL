"""Hidden-utility partner generation (inspired by HSP, Yu et al. 2023) on MEAL's Overcooked.

Each partner is trained together with its own helper; the two have separate networks and different rewards:

  partner (agent_0):  team delivery reward + hidden utility  w_k . events(agent_0)
  helper  (agent_1):  team delivery reward + jax-aht's standard task shaping . events(agent_1)

The hidden utility of partner k weights per-pot onion placements and soup pickups (every pot is rewarded, one
preferred pot much more), onion and plate pickups, and the partner's own deliveries. The helper optimises the
task, so a partner biased towards, say, loading one pot still has someone to plate and deliver. Only the
partners are exported (``m{k}.pt`` + ``generation.json``, ``kind: jaxaht``, actor type ``mlp``); the helpers
are kept in ``helpers.pkl`` for reference.

On a layout with a tomato pile (e.g. ``gen-medium-1-tomato-bal-orders``) partner k also has a preferred recipe
k mod 4 (3o, 2o1t, 1o2t, 3t by number of tomatoes), which sets how its per-pot placement bonus splits between onions
and tomatoes (an onion or tomato specialist, or in between; the other ingredient keeps a small bonus). On an order
layout only soups of the currently ordered recipe pay, so the preference makes ingredient specialists, not recipe
conventions. Every delivered recipe gets the small ``other_recipe_bonus``. The helper rewards both ingredients alike.

On a chopping layout (``...-chop``) partner k also has a preferred cutting board, (k // num_pots) mod num_boards,
and a per-chop bonus there drawn from ``chop_choices`` (0 = no interest in chopping, large = a chopping
specialist); the other board gets a small bonus. The helper gets a small shaping reward for board placements,
chops and chopped pickups.

All ``num_partners`` pairs train in one compiled program (vmapped over pairs).

Default setting: orders + chopping layouts (``gen-medium-N-tomato-bal-orders-chop``), MEAL's cook time (20),
400-step episodes, 1e8 env steps per pair, pot bonuses of config A. Slow cooking (``--cook-time 40
--rollout-length 1000``) makes pairs use more pots but gave lower response Vendi on most kitchens.

    python -m experiments.partner_adaptation.partner_generation.hsp --layout gen-medium-25-tomato-bal-orders-chop --out DIR
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro
from flax.training.train_state import TrainState

import experiments.partner_adaptation.jax_aht_bridge  # noqa: F401  (bootstraps jax-aht)
from agents.mlp_actor_critic_agent import MLPActorCriticPolicy
from experiments.partner_adaptation.jax_aht_bridge.env_adapter import MealOvercookedAHT
from experiments.partner_adaptation.jax_aht_bridge.hf_partners import TeammateSpec, export_population
from meal.env.overcooked.common import NUM_RECIPES, RECIPE_NAMES
from meal.env.overcooked.layouts.resolve import layout_grid

# jax-aht's overcooked-v1 task shaping (identical for its tuned layouts), used for the helper
HELPER_PLACEMENT, HELPER_SOUP_PICKUP, HELPER_ONION_PICKUP, HELPER_PLATE_PICKUP = 0.5, 1.0, 0.1, 0.1
HELPER_BOARD_PLACE, HELPER_CHOP, HELPER_CHOPPED_PICKUP = 0.1, 0.1, 0.3


@dataclass
class HSPConfig:
    layout: str
    out: str
    num_partners: int = 6
    seed: int = 0
    weight_seed: int = 0
    # fixed cook time (env steps from a full pot to a ready soup)
    cook_time: int = 20
    # PPO (jax-aht's coord_ring IPPO/CoMeDi settings, 64 envs)
    num_envs: int = 64
    total_timesteps: float = 1e8  # joint env steps per pair
    rollout_length: int = 400  # also the episode length
    lr: float = 1e-3
    anneal_lr: bool = True
    update_epochs: int = 15
    num_minibatches: int = 8
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.1
    ent_coef: float = 0.05
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    activation: str = "tanh"
    fc_hidden_dim: int = 64
    # hidden utility: uniform ranges per pot, choices for the rest (delivery reward is 20 per soup)
    preferred_pot_placement: Tuple[float, float] = (8.0, 12.0)
    other_pot_placement: Tuple[float, float] = (0.25, 1.0)
    preferred_pot_soup_pickup: Tuple[float, float] = (5.0, 8.0)
    other_pot_soup_pickup: Tuple[float, float] = (0.25, 1.0)
    onion_pickup_choices: Tuple[float, ...] = (0.0, 0.5, 1.0)
    plate_pickup_choices: Tuple[float, ...] = (0.0, 0.5, 1.0)
    delivery_bonus_choices: Tuple[float, ...] = (0.0, 5.0, 10.0)
    # tomato layouts only: team bonus per delivered soup of any recipe, tomato pile pickups
    other_recipe_bonus: Tuple[float, float] = (0.25, 1.0)
    tomato_pickup_choices: Tuple[float, ...] = (0.0, 0.5, 1.0)
    # chopping layouts only: partner's bonus per chop on its preferred board (one value drawn per partner)
    chop_choices: Tuple[float, ...] = (0.0, 0.5, 1.5)


def sample_hidden_utilities(cfg: HSPConfig, event_names, num_pots: int) -> np.ndarray:
    """(num_partners, E) weights; partner k prefers pot k mod num_pots, so preferred pots rotate evenly."""
    rng = np.random.default_rng(cfg.weight_seed)
    E = len(event_names)
    W = np.zeros((cfg.num_partners, E), np.float32)
    col = {n: i for i, n in enumerate(event_names)}
    tomatoes = "tomato_in_pot_0" in col
    for k in range(cfg.num_partners):
        preferred = k % num_pots
        tomato_share = preferred_recipe(k, tomatoes) / (NUM_RECIPES - 1) if tomatoes else 0.0
        for j in range(num_pots):
            place = cfg.preferred_pot_placement if j == preferred else cfg.other_pot_placement
            soup = cfg.preferred_pot_soup_pickup if j == preferred else cfg.other_pot_soup_pickup
            w_place = rng.uniform(*place)
            W[k, col[f"soup_from_pot_{j}"]] = rng.uniform(*soup)
            if not tomatoes:
                W[k, col[f"onion_in_pot_{j}"]] = w_place
                continue
            # split the pot's placement bonus by the recipe's ingredients; the other ingredient keeps a small one
            floor = rng.uniform(*cfg.other_pot_placement)
            W[k, col[f"onion_in_pot_{j}"]] = max(w_place * (1 - tomato_share), floor)
            W[k, col[f"tomato_in_pot_{j}"]] = max(w_place * tomato_share, floor)
        if tomatoes:
            for name in RECIPE_NAMES:
                W[k, col[f"team_soup_{name}"]] = rng.uniform(*cfg.other_recipe_bonus)
            W[k, col["tomato_pickup"]] = rng.choice(cfg.tomato_pickup_choices)
        if "chop_0" in col:
            boards = sum(n.startswith("chop_") for n in col)
            pref_board = preferred_board(k, num_pots, boards)
            w_chop = rng.choice(cfg.chop_choices)
            for b in range(boards):
                W[k, col[f"chop_{b}"]] = w_chop if b == pref_board else rng.uniform(*cfg.other_pot_placement) * 0.25
        W[k, col["onion_pickup"]] = rng.choice(cfg.onion_pickup_choices)
        W[k, col["plate_pickup"]] = rng.choice(cfg.plate_pickup_choices)
        W[k, col["delivery"]] = rng.choice(cfg.delivery_bonus_choices)
    return W


def preferred_board(k: int, num_pots: int, num_boards: int) -> int:
    """Cutting board partner k prefers; varies across partners that share a preferred pot."""
    return (k // num_pots) % num_boards


def preferred_recipe(k: int, tomatoes: bool) -> int:
    """Recipe (number of tomatoes) partner k prefers; with 3 pots, 12 partners cover every (pot, recipe) pair."""
    return k % NUM_RECIPES if tomatoes else 0


def helper_utility(event_names, num_pots: int) -> np.ndarray:
    w = np.zeros(len(event_names), np.float32)
    col = {n: i for i, n in enumerate(event_names)}
    for j in range(num_pots):
        w[col[f"onion_in_pot_{j}"]] = HELPER_PLACEMENT
        w[col[f"soup_from_pot_{j}"]] = HELPER_SOUP_PICKUP
        if "tomato_in_pot_0" in col:
            w[col[f"tomato_in_pot_{j}"]] = HELPER_PLACEMENT
    if "tomato_pickup" in col:
        w[col["tomato_pickup"]] = HELPER_ONION_PICKUP
    for n in col:
        for prefix, v in (("board_place_", HELPER_BOARD_PLACE), ("chop_", HELPER_CHOP),
                          ("chopped_pickup_", HELPER_CHOPPED_PICKUP)):
            if n.startswith(prefix):
                w[col[n]] = v
    w[col["onion_pickup"]] = HELPER_ONION_PICKUP
    w[col["plate_pickup"]] = HELPER_PLATE_PICKUP
    return w


def make_train(cfg: HSPConfig, env: MealOvercookedAHT, policy: MLPActorCriticPolicy):
    a0, a1 = env.agents
    N, T = cfg.num_envs, cfg.rollout_length
    num_updates = int(cfg.total_timesteps // T // N)
    batch = N * T
    minibatch = batch // cfg.num_minibatches
    if num_updates < 1 or batch % cfg.num_minibatches:
        raise ValueError(f"need >= 1 update and num_envs*rollout_length divisible by num_minibatches "
                         f"(got {num_updates} updates, batch {batch}, {cfg.num_minibatches} minibatches)")
    action_dim = env.action_space().n

    def schedule(count):
        frac = 1.0 - (count // (cfg.num_minibatches * cfg.update_epochs)) / num_updates
        return cfg.lr * frac

    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                     optax.adam(schedule if cfg.anneal_lr else cfg.lr, eps=1e-5))
    avail = jnp.ones((N, action_dim))

    def gae(rew, val, done, last_val):
        def step(carry, x):
            g, nv = carry
            r, v, d = x
            delta = r + cfg.gamma * nv * (1 - d) - v
            g = delta + cfg.gamma * cfg.gae_lambda * (1 - d) * g
            return (g, v), g
        _, adv = jax.lax.scan(step, (jnp.zeros_like(last_val), last_val), (rew, val, done), reverse=True, unroll=16)
        return adv, adv + val

    def ppo_update(ts, obs, act, logp, val, adv, tgt, rng):
        flat = lambda x: x.reshape((batch,) + x.shape[2:])  # noqa: E731
        data = tuple(map(flat, (obs, act, logp, val, adv, tgt)))

        def epoch(carry, _):
            ts, rng = carry
            rng, k = jax.random.split(rng)
            perm = jax.random.permutation(k, batch)
            mbs = tuple(x[perm].reshape((cfg.num_minibatches, minibatch) + x.shape[1:]) for x in data)

            def mb_step(ts, mb):
                o, a, lp_old, v_old, ad, tg = mb

                def loss_fn(params):
                    pi, v = policy.network.apply(params, (o, jnp.ones((o.shape[0], action_dim))))
                    lp = pi.log_prob(a)
                    v_clip = v_old + (v - v_old).clip(-cfg.clip_eps, cfg.clip_eps)
                    v_loss = jnp.maximum(jnp.square(v - tg), jnp.square(v_clip - tg)).mean()
                    ratio = jnp.exp(lp - lp_old)
                    an = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * an).mean()
                    ent = pi.entropy().mean()
                    return pg + cfg.vf_coef * v_loss - cfg.ent_coef * ent, (pg, v_loss, ent)

                (loss, _), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.params)
                return ts.apply_gradients(grads=grads), loss

            ts, losses = jax.lax.scan(mb_step, ts, mbs)
            return (ts, rng), losses.mean()

        (ts, _), losses = jax.lax.scan(epoch, (ts, rng), None, cfg.update_epochs)
        return ts, losses.mean()

    def train(rng, w_partner, w_helper):
        rng, k0, k1, kr = jax.random.split(rng, 4)
        ts0 = TrainState.create(apply_fn=policy.network.apply, params=policy.init_params(k0), tx=tx)
        ts1 = TrainState.create(apply_fn=policy.network.apply, params=policy.init_params(k1), tx=tx)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(kr, N))
        weights = jnp.stack([w_partner, w_helper])  # (2, E)

        def update(carry, _):
            ts0, ts1, env_state, obs, rng = carry

            def env_step(c, _):
                env_state, obs, rng = c
                rng, ka, kb, ks = jax.random.split(rng, 4)
                pi0, v0 = policy.network.apply(ts0.params, (obs[a0], avail))
                pi1, v1 = policy.network.apply(ts1.params, (obs[a1], avail))
                act0, act1 = pi0.sample(seed=ka), pi1.sample(seed=kb)
                nobs, nstate, rew, done, info = jax.vmap(env.step)(jax.random.split(ks, N), env_state,
                                                                   {a0: act0, a1: act1})
                ev = info["events"]  # (N, 2, E)
                shaped = jnp.einsum("nae,ae->na", ev, weights)
                tr = dict(obs0=obs[a0], obs1=obs[a1], act0=act0, act1=act1,
                          lp0=pi0.log_prob(act0), lp1=pi1.log_prob(act1), v0=v0, v1=v1,
                          r0=rew[a0] + shaped[:, 0], r1=rew[a1] + shaped[:, 1],
                          done=done["__all__"].astype(jnp.float32), events=ev,
                          soups=info["soups"].sum(-1))
                return (nstate, nobs, rng), tr

            (env_state, obs, rng), tr = jax.lax.scan(env_step, (env_state, obs, rng), None, T)
            _, lv0 = policy.network.apply(ts0.params, (obs[a0], avail))
            _, lv1 = policy.network.apply(ts1.params, (obs[a1], avail))
            adv0, tg0 = gae(tr["r0"], tr["v0"], tr["done"], lv0)
            adv1, tg1 = gae(tr["r1"], tr["v1"], tr["done"], lv1)
            rng, u0, u1 = jax.random.split(rng, 3)
            ts0, l0 = ppo_update(ts0, tr["obs0"], tr["act0"], tr["lp0"], tr["v0"], adv0, tg0, u0)
            ts1, l1 = ppo_update(ts1, tr["obs1"], tr["act1"], tr["lp1"], tr["v1"], adv1, tg1, u1)
            episodes = jnp.maximum(tr["done"].sum(), 1.0)
            metrics = dict(soups_per_episode=tr["soups"].sum() / episodes,
                           events_per_episode=tr["events"].sum((0, 1)) / episodes,  # (2, E)
                           partner_return=tr["r0"].sum() / episodes, helper_return=tr["r1"].sum() / episodes,
                           loss=jnp.stack([l0, l1]))
            return (ts0, ts1, env_state, obs, rng), metrics

        (ts0, ts1, _, _, _), metrics = jax.lax.scan(update, (ts0, ts1, env_state, obs, rng), None, num_updates)
        return ts0.params, ts1.params, metrics

    return train, num_updates


def main(cfg: HSPConfig) -> Path:
    out = Path(cfg.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    env = MealOvercookedAHT(cfg.layout, random_reset=True, random_obj_state=True, max_steps=cfg.rollout_length,
                            do_reward_shaping=False, emit_events=True, cook_time=cfg.cook_time)
    obs_dim = int(env.observation_space().shape[0])
    policy = MLPActorCriticPolicy(env.action_space().n, obs_dim, activation=cfg.activation,
                                  fc_hidden_dim=cfg.fc_hidden_dim)
    names = env.event_names
    W = sample_hidden_utilities(cfg, names, env.num_pots)
    w_help = np.tile(helper_utility(names, env.num_pots), (cfg.num_partners, 1))
    train, num_updates = make_train(cfg, env, policy)
    print(f"hsp on {cfg.layout}: {cfg.num_partners} pairs, {env.num_pots} pots, {cfg.num_envs} envs, "
          f"{num_updates} PPO updates per pair, cook time {cfg.cook_time}, "
          f"episode length {cfg.rollout_length}", flush=True)
    start = time.time()
    rngs = jax.random.split(jax.random.PRNGKey(cfg.seed), cfg.num_partners)
    run = jax.jit(jax.vmap(train))
    p_params, h_params, metrics = jax.device_get(run(rngs, jnp.asarray(W), jnp.asarray(w_help)))
    seconds = round(time.time() - start, 1)
    members = [jax.tree.map(lambda x: np.asarray(x[k]), p_params) for k in range(cfg.num_partners)]
    final = {k: np.asarray(v)[:, -max(1, num_updates // 20):].mean(1) for k, v in metrics.items()}
    summary = []
    for k in range(cfg.num_partners):
        ev = final["events_per_episode"][k]  # (2, E)
        summary.append(dict(member_index=k, hidden_utility={n: float(W[k, i]) for i, n in enumerate(names)},
                            preferred_pot=k % env.num_pots,
                            preferred_board=(preferred_board(k, env.num_pots, env.num_boards)
                                             if env.chopping else None),
                            preferred_recipe=RECIPE_NAMES[preferred_recipe(k, env.tomatoes)],
                            soups_per_episode=float(final["soups_per_episode"][k]),
                            partner_events={n: round(float(ev[0, i]), 3) for i, n in enumerate(names)},
                            helper_events={n: round(float(ev[1, i]), 3) for i, n in enumerate(names)}))
    spec = TeammateSpec(set_name="meal", layout=cfg.layout, name="hsp", actor_type="mlp", run_path=str(out),
                        ckpt_key="partner_params", idx_list=list(range(cfg.num_partners)), pop_size=1)
    path = export_population(spec, members, out, source="meal-hsp", run=str(out), activation=cfg.activation,
                             fc_hidden_dim=cfg.fc_hidden_dim,
                             extra=dict(algorithm="hsp", seed=cfg.seed, config=asdict(cfg), event_names=list(names),
                                        helper_utility={n: float(w_help[0, i]) for i, n in enumerate(names)},
                                        layout_grid=layout_grid(cfg.layout), train_seconds=seconds,
                                        num_updates=num_updates, partners=summary))
    gen = json.loads(path.read_text())
    gen["trained_seat"] = "agent_0"  # partners act as agent_0 next to their helper
    path.write_text(json.dumps(gen, indent=2) + "\n")
    with open(out / "helpers.pkl", "wb") as f:
        pickle.dump({"helper_params": h_params}, f)
    np.savez_compressed(out / "curves.npz", **{k: np.asarray(v) for k, v in metrics.items()})
    for s in summary:
        pots = [s["partner_events"][f"onion_in_pot_{j}"] for j in range(env.num_pots)]
        hp = [s["helper_events"][f"onion_in_pot_{j}"] for j in range(env.num_pots)]
        recipes = ""
        if env.tomatoes:
            recipes = f", recipes served (pref {s['preferred_recipe']}) " + " ".join(
                f"{r}:{s['partner_events'][f'team_soup_{r}']:.1f}" for r in RECIPE_NAMES)
        print(f"m{s['member_index']}: pref pot {s['preferred_pot']}, {s['soups_per_episode']:.2f} soups/ep, "
              f"partner onions per pot {np.round(pots, 2).tolist()}, helper onions per pot {np.round(hp, 2).tolist()}"
              f"{recipes}", flush=True)
    print(f"wrote {cfg.num_partners} hsp partners to {out} in {seconds}s")
    return path


if __name__ == "__main__":
    main(tyro.cli(HSPConfig))
