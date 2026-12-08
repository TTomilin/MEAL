"""Concord's teammate recognizer: evaluate a task-incremental Concord ego without being told the partner id.

Follows Concord's ``src/run_recognizer.py`` and ``Recognizer`` (github.com/chenf-ai/Concord): a GRU reads the
partner's observation and its previous action, outputs a 32-d embedding, and is trained by MSE towards the learned
embedding of the true teammate, weighted by ``gamma ** (T - t - 1)`` (gamma 0.994, so the end of the episode counts
most), Adam 1e-3, gradient clip 5, dropout 0.3 after fc1 and after fc2. Training data are episodes of the ego (with
the true embedding) and every teammate of the bank, i.e. the recognizer has data from all teammates seen so far.
At test time the recognizer runs online and the ego acts with the predicted embedding (Concord's zero-shot mode).

    python -m experiments.partner_adaptation.concord_recognizer --run RUN_DIR [--collect-episodes 16]

Writes ``RUN_DIR/recognizer.json``: soups per partner with the true embedding (oracle, task-incremental) and with the
recognizer (domain-incremental), and how often the predicted embedding is closest to the true one.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

import experiments.partner_adaptation.jax_aht_bridge  # noqa: F401  (bootstraps jax-aht)
from experiments.partner_adaptation.concord import ConcordActorCritic
from experiments.partner_adaptation.jax_aht_bridge.heldout import make_aht_eval_env
from experiments.partner_adaptation.jax_aht_bridge.policies import JaxMarlCompatPolicy, make_jaxaht_policy
from meal.env.overcooked.layouts.resolve import resolve_layout

NUM_ACTIONS = 6


class Recognizer(nn.Module):
    hidden: int = 64
    out: int = 32
    dropout: float = 0.3

    @nn.compact
    def __call__(self, x, h, train: bool = False):
        x = nn.relu(nn.Dense(self.hidden, name="fc1")(x))
        x = nn.Dropout(self.dropout, deterministic=not train)(x)
        h, _ = nn.GRUCell(self.hidden, name="gru")(h, x)
        y = nn.Dense(self.out, name="fc2")(h)
        return h, y


def load_bank_partners(bank_path: Path):
    bank = json.loads(bank_path.read_text())
    base = bank_path.parent
    params, acts = [], set()
    for p in bank["partners"]:
        with open(base / p["checkpoint"], "rb") as f:
            params.append(pickle.load(f)["actor_params"])
        gen = json.loads((base / bank["populations"][p["population"]]["config"]).read_text())
        acts.add((gen["activation"], gen["fc_hidden_dim"]))
    assert len(acts) == 1, acts
    return jax.tree.map(lambda *x: jnp.stack(x), *params), acts.pop(), bank["layout"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="task-incremental Concord run directory of run_br")
    ap.add_argument("--collect-episodes", type=int, default=16, help="training episodes per teammate")
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--train-iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--gamma", type=float, default=0.994)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    assert cfg.get("ego_arch") == "concord" and cfg["use_task_id"], "needs a task-incremental Concord run"
    with open(run / f"params_seed{cfg['seed']}.pt", "rb") as f:
        ego_params = pickle.load(f)["actor_params"]
    P, (activation, hidden), layout_name = load_bank_partners(Path(cfg["partner_bank"]))
    n = jax.tree.leaves(P)[0].shape[0]
    layout = resolve_layout(layout_name)
    H, W = int(layout["height"]), int(layout["width"])
    T = int(cfg["num_steps"])
    env = make_aht_eval_env(layout, layout_name, max_steps=T, cook_time=int(cfg.get("cook_time") or 20))
    C = env._env.obs_channels
    a0, a1 = env.agents
    partner_policy = JaxMarlCompatPolicy(make_jaxaht_policy("mlp", H * W * C, NUM_ACTIONS, activation=activation,
                                                            fc_hidden_dim=hidden), H, W, test_mode=False)
    ego = ConcordActorCritic(NUM_ACTIONS, n, use_task_id=True, activation=cfg.get("activation", "relu"))
    embeds = ego_params["params"]["embed"]
    rec = Recognizer()

    def partner_act(pp, obs, key):
        a, _ = partner_policy.get_action(pp, obs.reshape(1, -1), jnp.zeros((1,), bool), None, None, key)
        return a.reshape(())

    def episode(key, pp, k, rec_params, mode):
        """mode 0: true embedding k, record inputs; mode 1: recognizer embedding online."""
        key, rk = jax.random.split(key)
        obs, state = env.reset(rk)
        h0 = jnp.zeros((rec.hidden,))

        def step(c, _):
            obs, state, prev_a1, h, soups, key = c
            key, k0, k1, ks = jax.random.split(key, 4)
            o = obs[a0].reshape(-1)
            x = jnp.concatenate([o, jax.nn.one_hot(prev_a1, NUM_ACTIONS)])
            h_new, pred = rec.apply(rec_params, x, h)
            e = jnp.where(mode == 1, pred, embeds[k])
            pi, _, _ = ego.apply(ego_params, o[None], env_idx=k, embedding=e)
            u0 = pi.sample(seed=k0)[0]
            u1 = partner_act(pp, obs[a1], k1)
            obs, state, _, _, info = env.step(ks, state, {a0: u0, a1: u1})
            soups = soups + sum(jnp.asarray(info["soups"][a]).reshape(()) for a in env.agents)
            return (obs, state, u1, h_new, soups, key), (x.astype(jnp.bfloat16), pred)

        init = (obs, state, jnp.int32(4), h0, jnp.zeros(()), key)
        (_, _, _, _, soups, _), (xs, preds) = jax.lax.scan(step, init, None, T)
        return soups, xs, preds

    x_dim = H * W * C + NUM_ACTIONS
    rec_params = rec.init(jax.random.PRNGKey(args.seed), jnp.zeros((x_dim,)), jnp.zeros((rec.hidden,)))
    run_eps = jax.jit(jax.vmap(episode, in_axes=(0, None, None, None, None)))

    # 1) collect: every teammate with its true embedding
    t0 = time.time()
    key = jax.random.PRNGKey(args.seed + 1)
    data, oracle = [], np.zeros((n, args.collect_episodes))
    for k in range(n):
        key, sk = jax.random.split(key)
        pk = jax.tree.map(lambda x, k=k: x[k], P)
        s, xs, _ = run_eps(jax.random.split(sk, args.collect_episodes), pk, k, rec_params, 0)
        data.append(xs)
        oracle[k] = np.asarray(s)
        print(f"teammate {k}: oracle {oracle[k].mean():5.2f} soups", flush=True)
    X = jnp.stack(data)  # (n, E, T, x_dim) bf16
    print(f"collected {X.shape} in {time.time() - t0:.0f}s", flush=True)

    # 2) train the recognizer (Concord: MSE to the teammate's embedding, weight gamma^(T-t-1))
    wts = args.gamma ** jnp.arange(T - 1, -1, -1, dtype=jnp.float32)
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(1e-3))
    opt_state = opt.init(rec_params)

    def loss_fn(p, xb, eb, dkey):
        def run_seq(x_seq, k):
            def f(h, x_t):
                return rec.apply(p, x_t.astype(jnp.float32), h, train=True, rngs={"dropout": jax.random.fold_in(k, 0)})
            _, ys = jax.lax.scan(f, jnp.zeros((rec.hidden,)), x_seq)
            return ys
        ys = jax.vmap(run_seq)(xb, jax.random.split(dkey, xb.shape[0]))  # (B, T, 32)
        mse = jnp.mean((ys - eb[:, None, :]) ** 2, -1)  # (B, T)
        return jnp.mean(jnp.sum(mse * wts, -1))

    @jax.jit
    def train_step(p, s, key, X):
        k1, k2, k3 = jax.random.split(key, 3)
        ti = jax.random.randint(k1, (args.batch,), 0, n)
        ei = jax.random.randint(k2, (args.batch,), 0, args.collect_episodes)
        xb, eb = X[ti, ei], embeds[ti]
        loss, g = jax.value_and_grad(loss_fn)(p, xb, eb, k3)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss

    for it in range(args.train_iters):
        key, sk = jax.random.split(key)
        rec_params, opt_state, loss = train_step(rec_params, opt_state, sk, X)
        if it % 500 == 0 or it == args.train_iters - 1:
            print(f"recognizer iter {it}: loss {float(loss):.4f}", flush=True)

    # 3) evaluate: ego with the recognizer's online embedding vs the true one
    res = {"oracle": [], "recognizer": [], "nearest_correct": []}
    for k in range(n):
        key, sk = jax.random.split(key)
        pk = jax.tree.map(lambda x, k=k: x[k], P)
        s, _, preds = run_eps(jax.random.split(sk, args.eval_episodes), pk, k, rec_params, 1)
        d = jnp.sum((preds[..., None, :] - embeds[None, None]) ** 2, -1)  # (E, T, n)
        acc = float(jnp.mean(jnp.argmin(d, -1) == k))
        res["recognizer"].append(float(np.mean(s)))
        res["oracle"].append(float(oracle[k].mean()))
        res["nearest_correct"].append(acc)
        print(f"teammate {k}: recognizer {np.mean(s):5.2f} soups (oracle {oracle[k].mean():5.2f}), "
              f"nearest embedding correct {acc:.2f}", flush=True)
    res.update(mean_oracle=float(np.mean(res["oracle"])), mean_recognizer=float(np.mean(res["recognizer"])),
               mean_nearest_correct=float(np.mean(res["nearest_correct"])), args=vars(args))
    (run / "recognizer.json").write_text(json.dumps(res, indent=1))
    print(f"mean soups: oracle {res['mean_oracle']:.2f}, recognizer {res['mean_recognizer']:.2f}; "
          f"nearest embedding correct {res['mean_nearest_correct']:.2f}")


if __name__ == "__main__":
    main()
