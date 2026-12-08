"""Layout names that resolve to a layout dict: MEAL presets plus procedurally generated kitchens.

A generated layout is named ``gen-<difficulty>-<seed>`` (e.g. ``gen-easy-3``). The name is the whole identity:
``generate_layout(difficulty=..., seed=...)`` is deterministic, so every stage of a pipeline (partner generation,
the partner bank, BR training, evaluation) rebuilds the same kitchen from the name alone, and the name can be used
as a directory and bank key like a preset name. Record ``layout_grid(name)`` next to artefacts as provenance: it
changes if the generator itself is changed.

Any of these names with the suffix ``-tomato`` (e.g. ``gen-medium-1-tomato``) is the same kitchen with one counter
turned into a tomato pile, which switches the environment to tomato recipes: ``-tomato`` puts the pile as far
from the onions as possible, ``-tomato-bal`` where it is about as close to the pots as the onions but nearest
to a different pot (see ``add_tomato_pile``).

A tomato name may end in ``-orders`` (e.g. ``gen-medium-1-tomato-bal-orders``) to switch on order mode: one mixed
recipe (2 onions + 1 tomato or 1 onion + 2 tomatoes) is ordered at a time, drawn again after every delivery, and only
a soup of the ordered recipe pays (see ``Overcooked(orders=...)``). The layout dict then carries ``order_tomatoes``,
the orderable recipes by number of tomatoes.

Any of these names may end in ``-chop`` (e.g. ``gen-medium-1-tomato-bal-orders-chop``): two counters become cutting
boards ('C', see ``add_cutting_boards``) and ingredients must be chopped before they go into a pot.
"""
from __future__ import annotations

import contextlib
import io
import re
from collections import deque

import numpy as np
from functools import lru_cache
from typing import Optional, Tuple

from flax.core.frozen_dict import FrozenDict

from meal.env.overcooked.difficulty_config import DIFFICULTY_PARAMS
from meal.env.overcooked.layouts.presets import layout_grid_to_dict, overcooked_layouts

GENERATED_PREFIX = "gen"
_GENERATED_RE = re.compile(rf"^{GENERATED_PREFIX}-([a-z]+)-(\d+)$")
TOMATO_SUFFIX = "-tomato"
TOMATO_PLACEMENTS = {"-tomato-bal": "balanced", "-tomato": "far"}  # suffix -> add_tomato_pile placement
ORDERS_SUFFIX = "-orders"
CHOP_SUFFIX = "-chop"
NUM_BOARDS = 2
ORDER_TOMATOES = (1, 2)  # orderable recipes of an -orders layout, by number of tomatoes (2o1t, 1o2t)
NAME_FORMS = (f"a MEAL preset or '{GENERATED_PREFIX}-<{'|'.join(DIFFICULTY_PARAMS)}>-<seed>', "
              f"optionally followed by {' or '.join(repr(k) for k in TOMATO_PLACEMENTS)} "
              f"(then optionally {ORDERS_SUFFIX!r}), then optionally {CHOP_SUFFIX!r}")


def generated_layout_name(difficulty: str, seed: int) -> str:
    if difficulty not in DIFFICULTY_PARAMS:
        raise ValueError(f"unknown difficulty {difficulty!r}; choose from {sorted(DIFFICULTY_PARAMS)}")
    if int(seed) < 0:
        raise ValueError(f"generated layout seed must be non-negative, got {seed}")
    return f"{GENERATED_PREFIX}-{difficulty}-{int(seed)}"


def parse_generated_name(name: str) -> Optional[Tuple[str, int]]:
    """``(difficulty, seed)`` for a generated layout name, ``None`` for any other name."""
    match = _GENERATED_RE.match(name)
    if match is None:
        return None
    difficulty, seed = match.group(1), int(match.group(2))
    if difficulty not in DIFFICULTY_PARAMS:
        raise ValueError(f"layout {name!r}: unknown difficulty {difficulty!r}; choose from {sorted(DIFFICULTY_PARAMS)}")
    return difficulty, seed


@lru_cache(maxsize=None)
def _generated_grid(difficulty: str, seed: int) -> str:
    from meal.env.overcooked.generation.layout_generator import generate_layout
    with contextlib.redirect_stdout(io.StringIO()):  # the generator prints every rejected attempt
        grid, _ = generate_layout(num_agents=2, difficulty=difficulty, seed=seed)
    return grid


def _nbrs(y: int, x: int):
    return ((y + dy, x + dx) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)))


def _walker(rows):
    """Breadth-first walking distances over the floor cells of ``rows``: ``bfs(sources) -> {cell: distance}``."""
    floor = {(y, x) for y, r in enumerate(rows) for x, c in enumerate(r) if c in (" ", "A")}

    def bfs(sources):
        dist, q = {c: 0 for c in sources}, deque(sources)
        while q:
            c = q.popleft()
            for n in _nbrs(*c):
                if n in floor and n not in dist:
                    dist[n] = dist[c] + 1
                    q.append(n)
        return dist
    return bfs


def add_tomato_pile(grid: str, placement: str = "far") -> str:
    """``grid`` with one counter replaced by a tomato pile ('T'), on a counter agents can reach (it borders a floor
    cell reachable from the spawns). Ties go to the first counter in row-major order.

    far:      the counter farthest from the onion pile in walking distance (tomatoes cost more than onions).
    balanced: a counter whose nearest pot differs from the onion pile's nearest pot (if any counter has one), and
              whose distances to the pots best match the onion pile's: |nearest-pot distance difference| +
              0.5 |mean pot distance difference|. Tomatoes then cost about as much as onions, but onion and
              tomato soups are cheapest in different pots.
    """
    if placement not in ("far", "balanced"):
        raise ValueError(f"unknown tomato pile placement {placement!r}")
    rows = [list(r) for r in grid.strip("\n").split("\n")]
    H, W = len(rows), len(rows[0])
    if any("T" in r for r in rows):
        raise ValueError("grid already has a tomato pile")
    bfs = _walker(rows)
    reachable = bfs([(y, x) for y in range(H) for x in range(W) if rows[y][x] == "A"])
    onion_access = [n for y in range(H) for x in range(W) if rows[y][x] == "O" for n in _nbrs(y, x) if n in reachable]
    from_onion = bfs(onion_access)
    if placement == "balanced":
        best = _balanced_counter(rows, H, W, bfs, reachable, onion_access)
        rows[best[0]][best[1]] = "T"
        return "\n".join("".join(r) for r in rows)
    best, best_d = None, -1
    for y in range(H):
        for x in range(W):
            if rows[y][x] != "W":
                continue
            d = [from_onion[n] for n in _nbrs(y, x) if n in from_onion]
            if d and min(d) > best_d:
                best, best_d = (y, x), min(d)
    if best is None:
        raise ValueError("no reachable counter for a tomato pile")
    rows[best[0]][best[1]] = "T"
    return "\n".join("".join(r) for r in rows)


def _balanced_counter(rows, H, W, bfs, reachable, onion_access):
    pots = [(y, x) for y in range(H) for x in range(W) if rows[y][x] == "P"]
    pot_dist = [bfs([n for n in _nbrs(*p) if n in reachable]) for p in pots]  # walking distance to each pot

    def profile(access):
        return [min((d[a] for a in access if a in d), default=float("inf")) for d in pot_dist]

    onion = profile(onion_access)
    onion_pot = min(range(len(pots)), key=lambda j: onion[j])
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    scored = []
    for y in range(H):
        for x in range(W):
            if rows[y][x] != "W":
                continue
            access = [n for n in _nbrs(y, x) if n in reachable]
            if not access:
                continue
            prof = profile(access)
            if min(prof) == float("inf"):
                continue
            other_pot = min(range(len(pots)), key=lambda j: prof[j]) != onion_pot
            cost = abs(min(prof) - min(onion)) + 0.5 * abs(mean(prof) - mean(onion))
            scored.append((not other_pot, cost, y, x))
    if not scored:
        raise ValueError("no reachable counter for a tomato pile")
    _, _, y, x = min(scored)
    return y, x


def small_regions(grid: str, min_cells: int = 8):
    """Sizes of walkable regions smaller than ``min_cells``. jax-aht's random reset puts the two agents in different
    regions when a kitchen has several, so a tiny one traps an agent (e.g. gen-medium-6, -8, -19)."""
    rows = grid.strip("\n").split("\n")
    free = {(y, x) for y, r in enumerate(rows) for x, c in enumerate(r) if c in " A"}
    sizes, seen = [], set()
    for start in free:
        if start in seen:
            continue
        stack, size = [start], 0
        seen.add(start)
        while stack:
            y, x = stack.pop()
            size += 1
            for nb in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if nb in free and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        sizes.append(size)
    return sorted(s for s in sizes if s < min_cells)


def _split_chop(name: str) -> Tuple[str, bool]:
    """(name without a trailing ``-chop``, whether it had it)."""
    if name.endswith(CHOP_SUFFIX):
        return name[: -len(CHOP_SUFFIX)], True
    return name, False


def add_cutting_boards(grid: str, n: int = NUM_BOARDS) -> str:
    """``grid`` with ``n`` counters turned into cutting boards ('C'). Boards go on reachable counters on the way
    from the ingredient piles to the pots: each board minimises (walking distance from the nearest ingredient pile)
    + (walking distance to the nearest pot). Later boards prefer a different nearest pot than earlier ones and
    are never next to another board, so the kitchen offers distinct chopping spots. Ties go row-major."""
    rows = [list(r) for r in grid.strip("\n").split("\n")]
    H, W = len(rows), len(rows[0])
    bfs = _walker(rows)
    reachable = bfs([(y, x) for y in range(H) for x in range(W) if rows[y][x] == "A"])
    access = lambda y, x: [nb for nb in _nbrs(y, x) if nb in reachable]  # noqa: E731
    piles = [a for y in range(H) for x in range(W) if rows[y][x] in "OT" for a in access(y, x)]
    from_pile = bfs(piles)
    pots = [(y, x) for y in range(H) for x in range(W) if rows[y][x] == "P"]
    pot_dist = [bfs(access(*p)) for p in pots]
    cands = []
    for y in range(H):
        for x in range(W):
            acc = access(y, x)
            if rows[y][x] != "W" or not acc:
                continue
            d_pile = min(from_pile.get(a, float("inf")) for a in acc)
            d_pots = [min(d.get(a, float("inf")) for a in acc) for d in pot_dist]
            near = min(range(len(pots)), key=lambda j: d_pots[j])
            cands.append((d_pile + d_pots[near], y, x, near))
    cands.sort()
    chosen = []
    for _ in range(n):
        used = {c[3] for c in chosen}
        ok = [c for c in cands if c not in chosen
              and all(abs(c[1] - b[1]) + abs(c[2] - b[2]) > 1 for b in chosen)]
        fresh = [c for c in ok if c[3] not in used]
        pick = (fresh or ok or [None])[0]
        if pick is None:
            raise ValueError("not enough reachable counters for cutting boards")
        chosen.append(pick)
    for _, y, x, _ in chosen:
        rows[y][x] = "C"
    return "\n".join("".join(r) for r in rows)


def _split_orders(name: str) -> Tuple[str, bool]:
    """(name without its order and chop suffixes, whether it had ``-orders``); ``-orders`` needs a tomato suffix
    before it."""
    name = _split_chop(name)[0]
    if name.endswith(ORDERS_SUFFIX):
        base = name[: -len(ORDERS_SUFFIX)]
        if _split_tomato(base)[1] is None:
            raise ValueError(f"layout {name!r}: {ORDERS_SUFFIX!r} needs a tomato layout, "
                             f"e.g. 'gen-medium-1-tomato-bal{ORDERS_SUFFIX}'")
        return base, True
    return name, False


def _split_tomato(name: str) -> Tuple[str, Optional[str]]:
    """(base name, tomato pile placement or None); trailing order and chop suffixes are ignored."""
    name = _split_chop(name)[0]
    if name.endswith(ORDERS_SUFFIX):
        name = name[: -len(ORDERS_SUFFIX)]
    for suffix, placement in TOMATO_PLACEMENTS.items():
        if name.endswith(suffix):
            return name[: -len(suffix)], placement
    return name, None


def is_known_layout(name: str) -> bool:
    base, _ = _split_tomato(name)
    try:
        _split_orders(name)
        return base in overcooked_layouts or parse_generated_name(base) is not None
    except ValueError:
        return False


def layout_grid(name: str) -> Optional[str]:
    """The grid string of a generated, tomato or chopping layout; ``None`` for plain presets (their name is
    already stable)."""
    stem, chop = _split_chop(name)
    if chop:
        base = _split_orders(stem)[0]
        grid = layout_grid(base)
        return add_cutting_boards(grid if grid is not None else _preset_grid(base))
    base, tomato = _split_tomato(name)
    parsed = parse_generated_name(base)
    if tomato:
        grid = _generated_grid(*parsed) if parsed else _preset_grid(base)
        return add_tomato_pile(grid, tomato)
    return _generated_grid(*parsed) if parsed else None


def _preset_grid(name: str) -> str:
    """Rebuild a preset's grid string from its layout dict."""
    if name not in overcooked_layouts:
        raise ValueError(f"unknown layout {name!r}: expected {NAME_FORMS}; presets: {sorted(overcooked_layouts)}")
    lay = overcooked_layouts[name]
    H, W = int(lay["height"]), int(lay["width"])
    cells = [" "] * (H * W)
    for key, ch in (("wall_idx", "W"), ("goal_idx", "X"), ("plate_pile_idx", "B"), ("onion_pile_idx", "O"),
                    ("pot_idx", "P"), ("agent_idx", "A")):
        for i in lay[key]:
            cells[int(i)] = ch
    return "\n".join("".join(cells[r * W:(r + 1) * W]) for r in range(H))


def resolve_layout(name: str) -> FrozenDict:
    """The layout dict for ``name`` (see the module docstring for the name forms)."""
    stem, chop = _split_chop(name)
    base, orders = _split_orders(stem)
    if orders or chop:
        lay = dict(layout_grid_to_dict(layout_grid(name) if chop else layout_grid(base)))
        if orders:
            lay["order_tomatoes"] = np.asarray(ORDER_TOMATOES, np.int32)
        return FrozenDict(lay)
    if _split_tomato(name)[1]:
        return FrozenDict(layout_grid_to_dict(layout_grid(name)))
    if name in overcooked_layouts:
        return FrozenDict(overcooked_layouts[name])
    parsed = parse_generated_name(name)
    if parsed is None:
        raise ValueError(f"unknown layout {name!r}: expected {NAME_FORMS}; presets: {sorted(overcooked_layouts)}")
    return FrozenDict(layout_grid_to_dict(_generated_grid(*parsed)))
