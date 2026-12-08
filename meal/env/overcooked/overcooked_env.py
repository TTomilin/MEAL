from enum import IntEnum
from typing import Tuple, Dict

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.core.frozen_dict import FrozenDict
from jax import lax

from meal.env.multi_agent_env import MultiAgentEnv
from meal.env.overcooked.common import (
    OBJECT_TO_INDEX,
    OBJECT_INDEX_TO_VEC,
    DIR_TO_VEC,
    EVENT_NAMES,
    TOMATO_EVENT_NAMES,
    ORDER_EVENT_NAMES,
    CHOP_EVENT_NAMES,
    CHOPPED_BY_BOARD_ITEM,
    RECIPE_NAMES,
    DISH_BY_TOMATOES,
    IS_DISH,
    NUM_RECIPES,
    SOUP_TOMATOES,
    make_overcooked_map)
from meal.env.overcooked.generation.layout_generator import generate_layout
from meal.env.overcooked.layouts.presets import overcooked_layouts as layouts
from meal.env.utils import spaces
from meal.env.overcooked.difficulty_config import get_difficulty_params

BASE_REW_SHAPING_PARAMS = {
    "PLACEMENT_IN_POT_REW": 3,  # reward for putting ingredients
    "PLATE_PICKUP_REWARD": 3,  # reward for picking up a plate
    "SOUP_PICKUP_REWARD": 5,  # reward for picking up a ready soup
    "DROP_COUNTER_REWARD": 0,
    "DISH_DISP_DISTANCE_REW": 0,
    "POT_DISTANCE_REW": 0,
    "SOUP_DISTANCE_REW": 0,
}

# Pot status indicated by an integer, which ranges from 23 to 0
POT_EMPTY_STATUS = 23  # 22 = 1 onion in pot; 21 = 2 onions in pot; 20 = 3 onions in pot
POT_FULL_STATUS = 20  # 3 onions. Below this status, pot is cooking, and status acts like a countdown timer.
MAX_ONIONS_IN_POT = 3  # A pot has at most 3 onions. A soup contains exactly 3 onions.


class Actions(IntEnum):
    # Turn left, turn right, move forward
    up = 0
    down = 1
    right = 2
    left = 3
    stay = 4
    interact = 5


@struct.dataclass
class State:
    agent_pos: chex.Array
    agent_dir: chex.Array
    agent_dir_idx: chex.Array
    agent_inv: chex.Array
    goal_pos: chex.Array
    pot_pos: chex.Array
    goal_mask: chex.Array  # (MAX_GOALS,) bool
    pot_mask: chex.Array  # (MAX_POTS,) bool
    wall_map: chex.Array
    maze_map: chex.Array
    time: int
    terminal: bool
    task_id: int
    pot_empty_status: int
    pot_full_status: int
    max_onions_in_pot: int
    order: chex.Array = None  # order mode only: number of tomatoes in the recipe currently ordered


POT_READY_STATUS = 0

URGENCY_CUTOFF = 40  # When this many time steps remain, the urgency layer is flipped on
DELIVERY_REWARD = 20


class Overcooked(MultiAgentEnv):
    """Vanilla Overcooked"""

    def __init__(
            self,
            layout=None,
            layout_name=None,
            difficulty: str = 'easy',
            random_reset: bool = False,
            max_steps: int = 1000,
            task_id: int = 0,
            num_agents: int = 2,
            agent_restrictions: dict = None,
            max_pots: int = 5,
            max_goals: int = 2,
            cook_time: int = 20,
            random_pot_size: bool = False,
            random_cook_time: bool = False,
            tomatoes: bool = None,
            recipe_rewards: Tuple[float, ...] = None,
            orders: Tuple[str, ...] = None,
            wrong_order_reward: float = 0.0,
            chopping: bool = None,
            chop_steps: int = 3,
            **env_kwargs
    ):
        """
        tomatoes: enable tomatoes and mixed recipes. ``None`` (default) enables them exactly when the layout has a
            tomato pile (``tomato_pile_idx``). A pot then cooks any 3 ingredients; the soup's recipe is its number of
            tomatoes (3o, 2o1t, 1o2t, 3t), held as a distinct dish object. Pot tiles store the number of tomatoes
            in maze channel 1. Without tomatoes the environment is unchanged.
        recipe_rewards: delivery reward per recipe, indexed by number of tomatoes (default 20 for every recipe).
        orders: order mode (needs tomatoes): the recipes that can be ordered, e.g. ``("2o1t", "1o2t")``. One order is
            open at a time, drawn uniformly from ``orders`` at reset and again after every delivery. Agents see it
            in two extra observation layers (26: onions, 27: tomatoes in the ordered recipe, over the whole grid). A soup of the ordered recipe pays its ``recipe_rewards`` entry; any other
            soup pays ``wrong_order_reward`` and does not count as a soup in ``info["soups"]``. ``None`` uses the
            layout's ``order_tomatoes`` if it has one (``-orders`` layout names), else no orders.
        chopping: ingredients must be chopped before they go into a pot. ``None`` (default) enables it exactly when
            the layout has cutting boards (``board_idx``, 'C' in the grid). A raw onion or tomato is put on an empty
            board, chopped with ``chop_steps`` interacts by an empty-handed agent, then taken off as a chopped
            ingredient; pots then accept only chopped ingredients. Board tiles keep their item (0 none, 1 onion,
            2 tomato) in maze channel 1 and the chops so far in channel 2. Six observation layers are appended
            (after the order layers): boards, onion on a board, tomato on a board, chops so far, chopped onions,
            chopped tomatoes (on counters or held).
        """
        super().__init__(num_agents=num_agents)
        self.max_pots = max_pots
        self.max_goals = max_goals
        self.cook_time = cook_time

        # 1) explicit layout given
        if layout is not None:
            self.layout = layout if isinstance(layout, FrozenDict) else FrozenDict(layout)
            self.layout_name = layout_name or "custom"
        # 2) named preset layout given
        elif layout_name is not None:
            if layout_name not in layouts:
                raise ValueError(f"Unknown layout_name '{layout_name}'. Available: {sorted(layouts.keys())}")
            self.layout = FrozenDict(layouts[layout_name])
            self.layout_name = layout_name
        # 3) otherwise: generate by difficulty
        else:
            grid, self.layout = generate_layout(num_agents=num_agents, difficulty=difficulty, **env_kwargs)
            self.layout_name = f"{difficulty}_gen_{task_id}"

        # Determine width/height.
        # If a layout is provided (custom or preset), trust its dimensions.
        # Otherwise (auto-generated by difficulty), use difficulty params.
        if layout is not None or layout_name is not None:
            self.height = int(self.layout["height"])
            self.width = int(self.layout["width"])
        else:
            params = get_difficulty_params(difficulty)
            self.height = params["height"]
            self.width = params["width"]


        # Observations given by 26 channels, most of which are boolean masks
        self.env_layers = 16  # Number of environment layers (static, dynamic, pot, soup, etc.)
        self.obs_channels = 18 + 4 * num_agents  # 26 when n = 2
        self.obs_shape = (self.width, self.height, self.obs_channels)

        self.difficulty = difficulty
        self.agents = [f"agent_{i}" for i in range(num_agents)]

        self.action_set = jnp.array([
            Actions.up,
            Actions.down,
            Actions.right,
            Actions.left,
            Actions.stay,
            Actions.interact,
        ], dtype=jnp.uint8)

        self.random_reset = random_reset
        self.max_steps = max_steps
        self.task_id = task_id
        self.agent_restrictions = agent_restrictions or {}
        # Precompute per-agent restriction arrays so process_interact can index them
        # by the *traced* player_idx it receives from lax.scan (a Python-level
        # f-string dict lookup there would silently never match, since the tracer's
        # repr is not "0"/"1"/...).
        self.agent_cannot_pick_onions = jnp.array([
            self.agent_restrictions.get(f"agent_{i}_cannot_pick_onions", False)
            for i in range(num_agents)
        ])
        self.agent_cannot_pick_plates = jnp.array([
            self.agent_restrictions.get(f"agent_{i}_cannot_pick_plates", False)
            for i in range(num_agents)
        ])
        self.random_pot_size = random_pot_size
        self.random_cook_time = random_cook_time

        has_tomato_pile = len(self.layout.get("tomato_pile_idx", ())) > 0
        self.tomatoes = has_tomato_pile if tomatoes is None else bool(tomatoes)
        if self.tomatoes and not has_tomato_pile:
            raise ValueError("tomatoes=True needs a layout with a tomato pile ('T' in the grid)")
        if has_tomato_pile and not self.tomatoes:
            raise ValueError("this layout has a tomato pile; it cannot be used with tomatoes=False")
        if self.tomatoes and random_pot_size:
            raise ValueError("recipes are 3-ingredient soups; random_pot_size is not supported with tomatoes")
        if recipe_rewards is not None and not self.tomatoes:
            raise ValueError("recipe_rewards needs tomatoes")
        recipe_rewards = (DELIVERY_REWARD,) * NUM_RECIPES if recipe_rewards is None else tuple(recipe_rewards)
        if len(recipe_rewards) != NUM_RECIPES:
            raise ValueError(f"recipe_rewards needs {NUM_RECIPES} values (by number of tomatoes), got {recipe_rewards}")
        self.recipe_rewards = jnp.asarray(recipe_rewards, jnp.float32)
        self.event_names = EVENT_NAMES + (TOMATO_EVENT_NAMES if self.tomatoes else ())

        if orders is None and "order_tomatoes" in self.layout:  # e.g. a '...-tomato-bal-orders' layout
            orders = tuple(RECIPE_NAMES[int(t)] for t in np.asarray(self.layout["order_tomatoes"]))
        self.order_mode = orders is not None
        if self.order_mode:
            if not self.tomatoes:
                raise ValueError("orders need tomatoes (a layout with a tomato pile)")
            unknown = [o for o in orders if o not in RECIPE_NAMES]
            if unknown or len(orders) == 0:
                raise ValueError(f"orders must be recipes from {RECIPE_NAMES}, got {orders}")
            self.orders = jnp.asarray([RECIPE_NAMES.index(o) for o in orders], jnp.int32)
            self.wrong_order_reward = float(wrong_order_reward)
            self.event_names = self.event_names + ORDER_EVENT_NAMES
            self.env_layers += 2
            self.obs_channels += 2
            self.obs_shape = (self.width, self.height, self.obs_channels)

        has_boards = len(self.layout.get("board_idx", ())) > 0
        self.chopping = has_boards if chopping is None else bool(chopping)
        if self.chopping and not has_boards:
            raise ValueError("chopping=True needs a layout with cutting boards ('C' in the grid)")
        if has_boards and not self.chopping:
            raise ValueError("this layout has cutting boards; it cannot be used with chopping=False")
        if self.chopping and random_pot_size:
            raise ValueError("random_pot_size is not supported with chopping")
        self.chop_steps = int(chop_steps)
        if self.chopping:
            self.event_names = self.event_names + CHOP_EVENT_NAMES
            self.env_layers += 6
            self.obs_channels += 6
            self.obs_shape = (self.width, self.height, self.obs_channels)

    # ─────────────────────────  observation  ──────────────────────

    def _pos_layers(self, state: State) -> chex.Array:
        """(n,H,W) – layer i has 1 at agent_i position."""
        H, W = self.height, self.width
        layers = jnp.zeros((self.num_agents, H, W), jnp.uint8)
        y, x = state.agent_pos[:, 1], state.agent_pos[:, 0]
        return layers.at[jnp.arange(self.num_agents), y, x].set(1)

    def get_obs(self, state: State) -> Dict[str, chex.Array]:
        """Return a full observation, of size (height x width x n_layers), where n_layers = 26.
        Layers are of shape (height x width) and  are binary (0/1) except where indicated otherwise.
        The obs is very sparse (most elements are 0), which prob. contributes to generalization problems in Overcooked.
        A v2 of this environment should have much more efficient observations, e.g. using item embeddings

        The list of channels is below. Agent-specific layers are ordered so that an agent perceives its layers first.
        Env layers are the same (and in same order) for both agents.

        Agent positions :
        0. position of agent i (1 at agent loc, 0 otherwise)
        1. position of agent (1-i)

        Agent orientations :
        2-5. agent_{i}_orientation_0 to agent_{i}_orientation_3 (layers are entirely zero except for the one orientation
        layer that matches the agent orientation. That orientation has a single 1 at the agent coordinates.)
        6-9. agent_{i-1}_orientation_{dir}

        Static env positions (1 where object of type X is located, 0 otherwise.):
        10. pot locations
        11. counter locations (table)
        12. onion pile locations
        13. tomato pile locations (tomato layers are included for consistency, but this env does not support tomatoes)
        14. plate pile locations
        15. delivery locations (goal)

        Pot and soup specific layers. These are non-binary layers:
        16. number of onions in pot (0,1,2,3) for elements corresponding to pot locations. Nonzero only for pots that
        have NOT started cooking yet. When a pot starts cooking (or is ready), the corresponding element is set to 0
        17. number of tomatoes in pot.
        18. number of onions in soup (0,3) for elements corresponding to either a cooking/done pot or to a soup (dish)
        ready to be served. This is a useless feature since all soups have exactly 3 onions, but it made sense in the
        full Overcooked where recipes can be a mix of tomatoes and onions
        19. number of tomatoes in soup
        20. pot cooking time remaining. [19 -> 1] for pots that are cooking. 0 for pots that are not cooking or done
        21. soup done. (Binary) 1 for pots done cooking and for locations containing a soup (dish). O otherwise.

        Variable env layers (binary):
        22. plate locations
        23. onion locations
        24. tomato locations

        Urgency:
        25. Urgency. The entire layer is 1 there are 40 or fewer remaining time steps. 0 otherwise

        Order mode only (28 channels):
        26. number of onions in the ordered recipe (whole layer)
        27. number of tomatoes in the ordered recipe (whole layer)

        Chopping only (6 more channels, after the order layers if any): cutting boards, onion on a board, tomato
        on a board, chops so far on a board, chopped onions, chopped tomatoes (on counters or held)
        """
        H, W = self.height, self.width
        maze = state.maze_map  # (H,W,3)

        # ────────────────────── build the 16 env layers ────────────────────────
        obj = maze[:, :, 0]  # tile indices
        pot_mask = (obj == OBJECT_TO_INDEX["pot"])
        dish_mask = (obj == OBJECT_TO_INDEX["dish"])

        pot_status = maze[:, :, 2] * pot_mask  # 0–23   at pot tiles

        onions_in_pot = jnp.minimum(state.pot_empty_status - pot_status,
                                    state.max_onions_in_pot) * (pot_status >= state.pot_full_status)

        onions_in_soup = (jnp.minimum(state.pot_empty_status - pot_status,
                                      state.max_onions_in_pot) * (pot_status < state.pot_full_status)
                          * pot_mask + state.max_onions_in_pot * dish_mask)

        pot_cook_time = pot_status * (pot_status < state.pot_full_status)
        if self.tomatoes:
            dish_mask = IS_DISH[obj]
            filling = pot_status >= state.pot_full_status
            pot_tomatoes = maze[:, :, 1].astype(jnp.int32) * pot_mask
            dish_tomatoes = SOUP_TOMATOES[obj] * dish_mask
            tomatoes_in_pot = pot_tomatoes * filling
            onions_in_pot = onions_in_pot - tomatoes_in_pot
            tomatoes_in_soup = pot_tomatoes * ~filling + dish_tomatoes
            onions_in_soup = (MAX_ONIONS_IN_POT - pot_tomatoes) * ~filling * pot_mask \
                + (MAX_ONIONS_IN_POT - dish_tomatoes) * dish_mask
        soup_ready = pot_mask * (pot_status == POT_READY_STATUS) + dish_mask
        urgency = jnp.ones_like(obj, jnp.uint8) * ((self.max_steps - state.time) < URGENCY_CUTOFF)

        # ────────────────────── agent-specific layers ──────────────────────────
        pos_layers = self._pos_layers(state)  # (n,H,W)

        # orientation one-hot layers
        ori_layers = jnp.zeros((4 * self.num_agents, H, W), jnp.uint8)
        idx = jnp.arange(self.num_agents)
        ori_layers = ori_layers.at[4 * idx + state.agent_dir_idx, :, :].set(
            pos_layers)

        # ────────────────────── assemble per-agent views ───────────────────────
        # Add agent inventory handling to environment layers
        agent_inv_items = jnp.expand_dims(state.agent_inv, (1, 2)) * pos_layers
        obj_with_inv = jnp.where(jnp.sum(pos_layers, 0), jnp.sum(agent_inv_items, 0), obj)
        soup_ready_with_inv = soup_ready + (jnp.sum(agent_inv_items, 0) == OBJECT_TO_INDEX["dish"]) * jnp.sum(
            pos_layers, 0)
        onions_in_soup_with_inv = onions_in_soup + (
                jnp.sum(agent_inv_items, 0) == OBJECT_TO_INDEX["dish"]) * state.max_onions_in_pot * jnp.sum(pos_layers,
                                                                                                            0)

        if self.tomatoes:
            held = jnp.sum(agent_inv_items, 0)
            on_agent = jnp.sum(pos_layers, 0)
            soup_ready_with_inv = soup_ready + IS_DISH[held] * on_agent
            onions_in_soup_with_inv = onions_in_soup + IS_DISH[held] * (MAX_ONIONS_IN_POT - SOUP_TOMATOES[held]) * on_agent
            tomatoes_in_soup_with_inv = tomatoes_in_soup + SOUP_TOMATOES[held] * on_agent
            tomato_layers = dict(
                pile=(obj_with_inv == OBJECT_TO_INDEX["tomato_pile"]).astype(jnp.uint8),
                in_pot=tomatoes_in_pot.astype(jnp.uint8),
                in_soup=tomatoes_in_soup_with_inv.astype(jnp.uint8),
                loose=(obj_with_inv == OBJECT_TO_INDEX["tomato"]).astype(jnp.uint8))
        else:
            tomato_layers = {k: jnp.zeros_like(obj, jnp.uint8) for k in ("pile", "in_pot", "in_soup", "loose")}

        # Rebuild env_layers with agent inventory
        env_layers_with_inv = jnp.stack([
            pot_mask.astype(jnp.uint8),  # 10
            (obj_with_inv == OBJECT_TO_INDEX["wall"]).astype(jnp.uint8),
            (obj_with_inv == OBJECT_TO_INDEX["onion_pile"]).astype(jnp.uint8),
            tomato_layers["pile"],  # tomato pile (zero without tomatoes)
            (obj_with_inv == OBJECT_TO_INDEX["plate_pile"]).astype(jnp.uint8),
            (obj_with_inv == OBJECT_TO_INDEX["goal"]).astype(jnp.uint8),  # 15
            onions_in_pot.astype(jnp.uint8),
            tomato_layers["in_pot"],  # tomatoes in pot
            onions_in_soup_with_inv.astype(jnp.uint8),
            tomato_layers["in_soup"],  # tomatoes in soup
            pot_cook_time.astype(jnp.uint8),  # 20
            soup_ready_with_inv.astype(jnp.uint8),
            (obj_with_inv == OBJECT_TO_INDEX["plate"]).astype(jnp.uint8),
            (obj_with_inv == OBJECT_TO_INDEX["onion"]).astype(jnp.uint8),
            tomato_layers["loose"],  # tomatoes
            urgency.astype(jnp.uint8),  # 25
        ], axis=0)  # → (16,H,W)
        if self.order_mode:
            order_layers = jnp.stack([jnp.full_like(obj, MAX_ONIONS_IN_POT - state.order, jnp.uint8),
                                      jnp.full_like(obj, state.order, jnp.uint8)])
            env_layers_with_inv = jnp.concatenate([env_layers_with_inv, order_layers], axis=0)
        if self.chopping:
            board = obj == OBJECT_TO_INDEX["board"]
            item = maze[:, :, 1] * board
            chop_layers = jnp.stack([
                board.astype(jnp.uint8),
                (item == 1).astype(jnp.uint8),
                (item == 2).astype(jnp.uint8),
                (maze[:, :, 2] * board).astype(jnp.uint8),
                (obj_with_inv == OBJECT_TO_INDEX["onion_chopped"]).astype(jnp.uint8),
                (obj_with_inv == OBJECT_TO_INDEX["tomato_chopped"]).astype(jnp.uint8)])
            env_layers_with_inv = jnp.concatenate([env_layers_with_inv, chop_layers], axis=0)

        # Generic n-agent observation structure
        views: Dict[str, chex.Array] = {}
        for i in range(self.num_agents):
            own_pos = pos_layers[i:i + 1]  # 1 layer
            others_pos = jnp.delete(pos_layers, i, axis=0)
            own_ori = ori_layers[4 * i:4 * (i + 1)]  # 4 layers
            others_ori = jnp.delete(ori_layers,
                                    slice(4 * i, 4 * (i + 1)), axis=0)  # 4(n-1)

            # Structure observations: [own_pos, others_pos, own_ori, others_ori, env_layers]
            # For 2 agents: others_pos is (1,H,W), for n>2: others_pos is aggregated to (1,H,W)
            if others_pos.shape[0] == 1:
                # Single other agent - use as is
                other_pos_layer = others_pos
            else:
                # Multiple other agents - aggregate their positions
                other_pos_layer = others_pos.sum(0, keepdims=True)

            layers = jnp.concatenate([
                own_pos,  # 1 layer: own position
                other_pos_layer,  # 1 layer: other agent(s) position
                own_ori,  # 4 layers: own orientation
                others_ori,  # 4(n-1) layers: other agents' orientations
                env_layers_with_inv,  # 16 layers: environment
            ], axis=0)

            views[f"agent_{i}"] = jnp.transpose(layers, (1, 2, 0))  # (H,W,C)

        return views

    # ───────────────────────── movement / step ────────────────────

    def _proposed_positions(self, state: State, action: chex.Array):
        is_move_action = jnp.logical_and(action != Actions.stay, action != Actions.interact)
        is_move_action_transposed = jnp.expand_dims(is_move_action, 0).transpose()

        # Calculate proposed positions
        fwd_pos = jnp.minimum(
            jnp.maximum(state.agent_pos + is_move_action_transposed * DIR_TO_VEC[jnp.minimum(action, 3)] \
                        + ~is_move_action_transposed * state.agent_dir, 0),
            jnp.array((self.width - 1, self.height - 1), dtype=jnp.uint32)
        )

        # Can't go past wall or goal
        def _wall_or_goal(fwd_position, wall_map, goal_pos, goal_mask):
            fwd_wall = wall_map.at[fwd_position[1], fwd_position[0]].get()
            # check equality against all goal positions, but mask out padded entries
            same = (goal_pos[:, 0] == fwd_position[0]) & (goal_pos[:, 1] == fwd_position[1])
            fwd_goal = jnp.any(same & goal_mask)
            return jnp.asarray(fwd_wall), jnp.asarray(fwd_goal)

        fwd_pos_has_wall, fwd_pos_has_goal = jax.vmap(_wall_or_goal, in_axes=(0, None, None, None))(
            fwd_pos, state.wall_map, state.goal_pos, state.goal_mask
        )
        fwd_pos_blocked = jnp.logical_or(fwd_pos_has_wall, fwd_pos_has_goal)
        fwd_pos_blocked = fwd_pos_blocked.flatten()[:self.num_agents]
        fwd_pos_blocked = fwd_pos_blocked.reshape((self.num_agents, 1))

        bounced = jnp.logical_or(fwd_pos_blocked, ~is_move_action_transposed)
        proposed = (bounced * state.agent_pos + (~bounced) * fwd_pos).astype(jnp.uint32)

        return proposed

    def _resolve_collisions(self, current, proposed):
        num_agents = current.shape[0]

        # same destination (collision)  ────────────────────────────────
        same_dest = (proposed[:, None, :] == proposed[None, :, :]).all(-1)
        coll = (same_dest.sum(-1) > 1)  # True if ≥2 agents share a tile
        blocked = coll  # if no other agents → no swap test

        # swap places and circular movements ──────────────────────────
        if num_agents > 1:
            # Check for direct pairwise swaps (i ↔ j)
            swap = ((proposed[:, None, :] == current[None, :, :]).all(-1) &
                    (proposed[None, :, :] == current[:, None, :]).all(-1))
            # ignore i==j diagonal ─ we only care about pairs (i ≠ j)
            swap = swap & (~jnp.eye(num_agents, dtype=bool))

            # Check for circular movements (A→B→C→A, etc.)
            # An agent is part of a circular movement if it's moving to another agent's
            # current position AND that other agent is also moving

            # Find agents that are actually moving (not staying in place)
            is_moving = ~(proposed == current).all(-1)

            # Create a matrix where entry (i,j) is True if agent i is moving to agent j's current position
            moving_to_agent_pos = (proposed[:, None, :] == current[None, :, :]).all(-1)
            moving_to_agent_pos = moving_to_agent_pos & (~jnp.eye(num_agents, dtype=bool))  # ignore self

            # An agent is blocked if it's moving to another agent's position AND that other agent is also moving
            # This prevents both simple swaps and circular movements
            # For each agent, check if it's moving to any other moving agent's current position
            targets_moving_agents = moving_to_agent_pos & is_moving[None, :]  # broadcast is_moving
            circular_blocked = targets_moving_agents.any(axis=1)  # True if agent targets any moving agent

            blocked = coll | swap.any(-1) | circular_blocked

        return jnp.where(blocked[:, None], current, proposed).astype(jnp.uint32)

    def step_agents(self, key, state, action):
        assert action.shape == (self.num_agents,)
        # positions ------------------------------------------------------------
        proposed = self._proposed_positions(state, action)
        agent_pos = self._resolve_collisions(state.agent_pos, proposed).astype(jnp.uint32)

        # directions -----------------------------------------------------------
        agent_dir_idx = jnp.where(action < 4, action, state.agent_dir_idx)
        agent_dir = DIR_TO_VEC[agent_dir_idx]

        # >>> this is the square the agent is facing <<<
        fwd_pos_all = agent_pos + agent_dir  # shape (n, 2)

        # ---------------------------------------------------------------------
        # interactions – sequential scan
        # ---------------------------------------------------------------------
        order_keys = jax.random.split(key, self.num_agents)

        def body(carry, idx):
            maze, inv, rew, shaped, soups, events, order = carry
            # only process when the agent actually pressed INTERACT
            maze_new, inv_i, r_i, s_i, events_i = lax.cond(
                action[idx] == Actions.interact,
                lambda _: self.process_interact(
                    maze, state.wall_map, fwd_pos_all,
                    inv, idx, state.agent_pos, agent_pos,
                    agent_dir_idx, state.pot_pos,
                    state.pot_empty_status, state.pot_full_status, order),
                # no-op branch
                lambda _: (maze, inv[idx], 0., 0., jnp.zeros(len(self.event_names), jnp.float32)),
                operand=None,
            )
            inv = inv.at[idx].set(inv_i)
            rew = rew.at[idx].add(r_i)
            shaped = shaped.at[idx].set(s_i)
            # Soups delivered by this agent (the "deliveries" event; in order mode only soups of the ordered recipe)
            soup_event = self.event_names.index("order_deliveries" if self.order_mode else "deliveries")
            soups = soups.at[idx].set(events_i[soup_event])
            events = events.at[idx].set(events_i)
            if self.order_mode:  # a delivery closes the order, opens a new one
                delivered = events_i[EVENT_NAMES.index("deliveries")] > 0
                order = jnp.where(delivered, jax.random.choice(order_keys[idx], self.orders), order)
            return (maze_new, inv, rew, shaped, soups, events, order), None

        init_carry = (state.maze_map, state.agent_inv,
                      jnp.zeros((self.num_agents,), jnp.float32),
                      jnp.zeros((self.num_agents,), jnp.float32),
                      jnp.zeros((self.num_agents,), jnp.float32),
                      jnp.zeros((self.num_agents, len(self.event_names)), jnp.float32),
                      state.order)

        (maze_map, agent_inv, reward, shaped_r, soups_delivered, events, order), _ = lax.scan(
            body, init_carry, jnp.arange(self.num_agents))

        # ─── tick every pot exactly once per env-step ────────────────────────
        def tick_one(carry, i):
            maze = carry
            pos = state.pot_pos[i]  # (2,)
            is_real = state.pot_mask[i]  # bool
            y, x = pos[1], pos[0]

            status = maze.at[y, x, -1].get()
            cooking = (status <= state.pot_full_status) & (status > POT_READY_STATUS)
            new_status = jnp.where(cooking, status - 1, status)

            # only write back if this is a real pot
            maze = jax.lax.cond(
                is_real,
                lambda _: maze.at[y, x, -1].set(new_status),
                lambda _: maze,
                operand=None
            )
            return maze, None

        maze_map, _ = jax.lax.scan(tick_one, maze_map, jnp.arange(self.max_pots))

        # ─── repaint agents (always, not only on INTERACT) ───────────────────
        empty_vec = OBJECT_INDEX_TO_VEC[OBJECT_TO_INDEX["empty"]]
        maze_map = maze_map.at[state.agent_pos[:, 1], state.agent_pos[:, 0], :].set(empty_vec)

        def _agent_vec(dir_idx, idx):
            return jnp.array([OBJECT_TO_INDEX["agent"], 2 * idx, dir_idx], dtype=jnp.uint8)

        agent_tiles = jax.vmap(_agent_vec)(agent_dir_idx, jnp.arange(self.num_agents))
        maze_map = maze_map.at[agent_pos[:, 1], agent_pos[:, 0], :].set(agent_tiles)

        new_state = state.replace(
            agent_pos=agent_pos,
            agent_dir=agent_dir,
            agent_dir_idx=agent_dir_idx,
            agent_inv=agent_inv,
            maze_map=maze_map,
            terminal=False,
            order=order,
        )
        return new_state, reward, shaped_r, soups_delivered, events

    def step_env(
            self,
            key: chex.PRNGKey,
            state: State,
            actions: Dict[str, chex.Array],
    ) -> Tuple[Dict[str, chex.Array], State, Dict[str, float], Dict[str, bool], Dict]:
        """Perform single timestep state transition."""

        # convert incoming dict → jnp.array([a0,a1,…]) and apply action_set.take()
        if isinstance(actions, dict):
            action_indices = jnp.array([actions[a].flatten()[0] for a in self.agents], dtype=jnp.uint8)
        else:
            action_indices = actions

        # Use action_set.take() to convert indices to action values
        act_arr = self.action_set.take(indices=action_indices)

        state, reward, shaped_rewards, soups_delivered, events = self.step_agents(key, state, act_arr)

        state = state.replace(time=state.time + 1)

        done = self.is_terminal(state)
        state = state.replace(terminal=done)

        obs = self.get_obs(state)

        # package outputs back into dict form
        rew_dict = {a: reward[i] for i, a in enumerate(self.agents)}

        # shaped reward is already a length-n vector
        shaped_dict = {a: shaped_rewards[i] for i, a in enumerate(self.agents)}
        # Add soups dictionary
        soups_dict = {a: soups_delivered[i] for i, a in enumerate(self.agents)}
        events_dict = {a: events[i] for i, a in enumerate(self.agents)}
        done_dict = {a: done for a in self.agents} | {"__all__": done}
        info = {'shaped_reward': shaped_dict, 'soups': soups_dict, 'events': events_dict}

        return (
            lax.stop_gradient(obs),
            lax.stop_gradient(state),
            rew_dict,
            done_dict,
            info,
        )

    def reset(
            self,
            key: chex.PRNGKey,
    ) -> Tuple[Dict[str, chex.Array], State]:
        """Reset environment state based on `self.random_reset`

        If True, everything is randomized, including agent inventories and positions, pot states and items on counters
        If False, only resample agent orientations

        In both cases, the environment layout is determined by `self.layout`
        """

        # Whether to fully randomize the start state
        random_reset = self.random_reset
        layout = self.layout
        height = self.height
        width = self.width
        real_height = self.layout["height"]
        real_width = self.layout["width"]
        num_agents = self.num_agents
        all_pos = np.arange(height * width, dtype=jnp.uint32)

        wall_idx = layout.get("wall_idx")
        occupied = jnp.zeros_like(all_pos).at[wall_idx].set(1)

        # Start with everything as walls
        wall_map = jnp.ones((height, width), dtype=jnp.bool_)

        # Real wall_idx are flat indices in real_height x real_width
        wall_idx = self.layout.get("wall_idx")
        wall_y = wall_idx // real_width
        wall_x = wall_idx % real_width

        # Inside the real region, set walls according to layout and free space elsewhere
        wall_inside = jnp.zeros((real_height, real_width), dtype=jnp.bool_).at[wall_y, wall_x].set(True)
        wall_map = wall_map.at[:real_height, :real_width].set(wall_inside)

        # Reset agent position + dir
        key, subkey = jax.random.split(key)
        agent_idx = jax.random.choice(subkey, all_pos, shape=(num_agents,),
                                    p=(~occupied.astype(jnp.bool_)).astype(jnp.float32), replace=False)

        # Replace with fixed layout if applicable
        layout_agent_idx = layout.get("agent_idx", jnp.array([], dtype=jnp.uint32))
        if not random_reset and len(layout_agent_idx) > 0:
            if len(layout_agent_idx) >= num_agents:
                # Use the first num_agents positions from the layout
                agent_idx = layout_agent_idx[:num_agents]

                # If there are unused agent spawn positions in the layout, treat them as walls/counters
                if len(layout_agent_idx) > num_agents:
                    unused_agent_positions = layout_agent_idx[num_agents:]
                    # Add unused agent spawn positions to the wall map so they appear as counters
                    wall_map = wall_map.at[unused_agent_positions // width, unused_agent_positions % width].set(True)
            else:
                # Layout has fewer agent positions than requested
                # Use all available layout positions and generate random positions for the rest
                available_positions = layout_agent_idx
                needed_positions = num_agents - len(layout_agent_idx)

                # Mark layout positions as occupied
                occupied = occupied.at[available_positions].set(1)

                # Generate random positions for additional agents
                key, subkey = jax.random.split(key)
                additional_positions = jax.random.choice(
                    subkey, all_pos, shape=(needed_positions,),
                    p=(~occupied.astype(jnp.bool_)).astype(jnp.float32), replace=False
                )

                # Combine layout and random positions
                agent_idx = jnp.concatenate([available_positions, additional_positions])

        cook_time = self.cook_time
        max_onions_in_pot = MAX_ONIONS_IN_POT

        if self.random_cook_time:
            key, key_cook = jax.random.split(key)
            cook_time = jax.random.randint(key_cook, (), 10, 31)  # [10,30]
        if self.random_pot_size:
            key, key_pot = jax.random.split(key)
            max_onions_in_pot = jax.random.randint(key_pot, (), 1, 6)  # [1,5]

        pot_full_status = cook_time
        pot_empty_status = cook_time + max_onions_in_pot

        agent_pos = jnp.array([agent_idx % width, agent_idx // width],
                              dtype=jnp.uint32).transpose()  # dim = n_agents x 2

        key, subkey = jax.random.split(key)
        agent_dir_idx = jax.random.choice(subkey, jnp.arange(len(DIR_TO_VEC), dtype=jnp.int32), shape=(num_agents,))
        agent_dir = DIR_TO_VEC.at[agent_dir_idx].get()  # dim = n_agents x 2

        # Keep track of empty counter space (table)
        empty_table_mask = jnp.zeros_like(all_pos)
        empty_table_mask = empty_table_mask.at[wall_idx].set(1)

        goal_idx = layout.get("goal_idx")
        raw_goal_pos = jnp.stack([goal_idx % width, goal_idx // width], axis=1).astype(jnp.uint32)
        n_goals = raw_goal_pos.shape[0]
        pad_g = self.max_goals - n_goals
        goal_pos = jnp.pad(raw_goal_pos, ((0, pad_g), (0, 0)))
        goal_mask = jnp.concatenate(
            [jnp.ones((n_goals,), dtype=jnp.bool_), jnp.zeros((pad_g,), dtype=jnp.bool_)]
        )

        onion_pile_idx = layout.get("onion_pile_idx")
        onion_pile_pos = jnp.array([onion_pile_idx % width, onion_pile_idx // width], dtype=jnp.uint32).transpose()

        plate_pile_idx = layout.get("plate_pile_idx")
        plate_pile_pos = jnp.array([plate_pile_idx % width, plate_pile_idx // width], dtype=jnp.uint32).transpose()

        tomato_pile_pos = None
        if self.tomatoes:
            tomato_pile_idx = jnp.asarray(layout.get("tomato_pile_idx"))
            tomato_pile_pos = jnp.array([tomato_pile_idx % width, tomato_pile_idx // width],
                                        dtype=jnp.uint32).transpose()

        board_pos = None
        if self.chopping:
            board_idx = jnp.asarray(layout.get("board_idx"))
            board_pos = jnp.array([board_idx % width, board_idx // width], dtype=jnp.uint32).transpose()

        pot_idx = layout.get("pot_idx")
        raw_pot_pos = jnp.stack([pot_idx % width, pot_idx // width], axis=1).astype(jnp.uint32)
        n_pots = raw_pot_pos.shape[0]
        pad_p = self.max_pots - n_pots
        pot_pos = jnp.pad(raw_pot_pos, ((0, pad_p), (0, 0)))
        pot_mask = jnp.concatenate(
            [jnp.ones((n_pots,), dtype=jnp.bool_), jnp.zeros((pad_p,), dtype=jnp.bool_)]
        )

        key, subkey = jax.random.split(key)
        # Pot status is determined by a number between 0 (inclusive) and pot_empty_status+1 (exclusive)
        pot_status = jax.random.randint(subkey, (pot_idx.shape[0],), 0, pot_empty_status + 1)
        pot_status = pot_status * random_reset + (1 - random_reset) * jnp.ones((pot_idx.shape[0])) * pot_empty_status

        onion_pos = jnp.array([])
        plate_pos = jnp.array([])
        dish_pos = jnp.array([])

        maze_map = make_overcooked_map(
            wall_map,
            goal_pos,
            goal_mask,
            agent_pos,
            agent_dir_idx,
            plate_pile_pos,
            onion_pile_pos,
            pot_pos,
            pot_mask,
            pot_status,
            onion_pos,
            plate_pos,
            dish_pos,
            num_agents=self.num_agents,
            tomato_pile_pos=tomato_pile_pos,
            board_pos=board_pos,
        )
        if self.tomatoes:
            # pot tiles keep their number of tomatoes in channel 1 (start empty: onion-only random states)
            maze_map = maze_map.at[raw_pot_pos[:, 1], raw_pot_pos[:, 0], 1].set(0)

        # agent inventory (empty by default, can be randomized)
        key, subkey = jax.random.split(key)
        possible_items = jnp.array([OBJECT_TO_INDEX['empty'], OBJECT_TO_INDEX['onion'],
                                    OBJECT_TO_INDEX['plate'], OBJECT_TO_INDEX['dish']])
        random_agent_inv = jax.random.choice(subkey, possible_items, shape=(num_agents,), replace=True)
        agent_inv = random_reset * random_agent_inv + \
                    (1 - random_reset) * jnp.full((num_agents,), OBJECT_TO_INDEX['empty'])

        order = None
        if self.order_mode:
            key, key_order = jax.random.split(key)
            order = jax.random.choice(key_order, self.orders)

        state = State(
            agent_pos=agent_pos,
            agent_dir=agent_dir,
            agent_dir_idx=agent_dir_idx,
            agent_inv=agent_inv,
            goal_pos=goal_pos,
            pot_pos=pot_pos,
            goal_mask=goal_mask,
            pot_mask=pot_mask,
            wall_map=wall_map.astype(jnp.bool_),
            maze_map=maze_map,
            time=0,
            terminal=False,
            task_id=self.task_id,
            pot_empty_status=pot_empty_status,
            max_onions_in_pot=max_onions_in_pot,
            pot_full_status=pot_full_status,
            order=order,
        )

        obs = self.get_obs(state)

        return lax.stop_gradient(obs), lax.stop_gradient(state)

    def process_interact(
            self,
            maze_map: chex.Array,
            wall_map: chex.Array,
            fwd_pos_all: chex.Array,
            inventory_all: chex.Array,
            player_idx: int,
            agent_pos_prev: chex.Array,
            agent_pos_curr: chex.Array,
            agent_dir_idx_all: chex.Array,
            pot_pos: chex.Array,
            pot_empty_status: chex.Array,
            pot_full_status: chex.Array,
            order: chex.Array = None,
    ) -> Tuple[chex.Array, int, float, float, chex.Array]:
        """Assume agent took interact actions. Result depends on what agent is facing and what it is holding."""

        fwd_pos = fwd_pos_all[player_idx]
        inventory = inventory_all[player_idx]

        shaped_reward = 0.

        # Get object in front of agent (on the "table")
        maze_object_on_table = maze_map.at[fwd_pos[1], fwd_pos[0]].get()
        object_on_table = maze_object_on_table[0]  # Simple index

        # Booleans depending on what the object is
        object_is_pile = jnp.logical_or(object_on_table == OBJECT_TO_INDEX["plate_pile"],
                                        object_on_table == OBJECT_TO_INDEX["onion_pile"])
        if self.tomatoes:
            object_is_pile = object_is_pile | (object_on_table == OBJECT_TO_INDEX["tomato_pile"])
        object_is_pot = jnp.array(object_on_table == OBJECT_TO_INDEX["pot"])
        object_is_goal = jnp.array(object_on_table == OBJECT_TO_INDEX["goal"])
        object_is_agent = jnp.array(object_on_table == OBJECT_TO_INDEX["agent"])
        object_is_pickable = jnp.logical_or(
            jnp.logical_or(object_on_table == OBJECT_TO_INDEX["plate"], object_on_table == OBJECT_TO_INDEX["onion"]),
            object_on_table == OBJECT_TO_INDEX["dish"]
        )
        if self.tomatoes:
            object_is_pickable = object_is_pickable | (object_on_table == OBJECT_TO_INDEX["tomato"]) \
                | IS_DISH[object_on_table]
        if self.chopping:
            object_is_pickable = object_is_pickable | (object_on_table == OBJECT_TO_INDEX["onion_chopped"]) \
                | (object_on_table == OBJECT_TO_INDEX["tomato_chopped"])
        # Whether the object in front is counter space that the agent can drop on.
        is_table = jnp.logical_and(wall_map.at[fwd_pos[1], fwd_pos[0]].get(), ~object_is_pot)

        table_is_empty = jnp.logical_or(object_on_table == OBJECT_TO_INDEX["wall"],
                                        object_on_table == OBJECT_TO_INDEX["empty"])

        # Pot status (used if the object is a pot)
        pot_status = maze_object_on_table[-1]

        # Get inventory object, and related booleans
        inv_is_empty = jnp.array(inventory == OBJECT_TO_INDEX["empty"])
        object_in_inv = inventory
        holding_onion = jnp.array(object_in_inv == OBJECT_TO_INDEX["onion"])
        holding_plate = jnp.array(object_in_inv == OBJECT_TO_INDEX["plate"])
        holding_dish = jnp.array(object_in_inv == OBJECT_TO_INDEX["dish"])
        holding_tomato = jnp.array(False)
        holding_ingredient = holding_onion
        if self.tomatoes:
            holding_tomato = jnp.array(object_in_inv == OBJECT_TO_INDEX["tomato"])
            holding_ingredient = holding_onion | holding_tomato
            holding_dish = IS_DISH[object_in_inv]
            pot_tomatoes = maze_object_on_table[1].astype(jnp.int32)
        if self.chopping:  # pots take only chopped ingredients
            holding_onion = jnp.array(object_in_inv == OBJECT_TO_INDEX["onion_chopped"])
            holding_tomato = jnp.array(object_in_inv == OBJECT_TO_INDEX["tomato_chopped"]) & self.tomatoes
            holding_ingredient = holding_onion | holding_tomato

        # Interactions with pot. 3 cases: add onion if missing, collect soup if ready, do nothing otherwise
        case_1 = (pot_status > pot_full_status) * holding_ingredient * object_is_pot
        case_2 = (pot_status == POT_READY_STATUS) * holding_plate * object_is_pot
        case_3 = (pot_status > POT_READY_STATUS) * (pot_status <= pot_full_status) * object_is_pot
        else_case = ~case_1 * ~case_2 * ~case_3

        # give reward for placing onion in pot, and for picking up soup
        shaped_reward += case_1 * BASE_REW_SHAPING_PARAMS["PLACEMENT_IN_POT_REW"]
        shaped_reward += case_2 * BASE_REW_SHAPING_PARAMS["SOUP_PICKUP_REWARD"]

        # Update pot status and object in inventory
        new_pot_status = \
            case_1 * (pot_status - 1) \
            + case_2 * pot_empty_status \
            + case_3 * pot_status \
            + else_case * pot_status
        soup_dish = OBJECT_TO_INDEX["dish"]
        if self.tomatoes:
            soup_dish = jnp.asarray(DISH_BY_TOMATOES)[jnp.clip(pot_tomatoes, 0, NUM_RECIPES - 1)]
            new_pot_tomatoes = jnp.where(case_2, 0, pot_tomatoes + case_1 * holding_tomato)
        new_object_in_inv = \
            case_1 * OBJECT_TO_INDEX["empty"] \
            + case_2 * soup_dish \
            + case_3 * object_in_inv \
            + else_case * object_in_inv

        # Interactions with onion/plate piles and objects on counter
        # Pickup if: table, not empty, room in inv & object is not something unpickable (e.g. pot or goal)
        base_pickup_condition = is_table * ~table_is_empty * inv_is_empty * jnp.logical_or(object_is_pile,
                                                                                           object_is_pickable)

        # Apply agent restrictions if they exist. player_idx is a traced value here
        # (process_interact runs inside a lax.scan over agents), so restrictions must
        # be looked up via array indexing rather than a Python dict keyed by string.
        can_pick_onions = ~self.agent_cannot_pick_onions[player_idx]
        can_pick_plates = ~self.agent_cannot_pick_plates[player_idx]

        # Check if the object being picked up is restricted
        picking_up_onion = jnp.logical_or(object_on_table == OBJECT_TO_INDEX["onion_pile"],
                                          object_on_table == OBJECT_TO_INDEX["onion"])
        picking_up_plate = jnp.logical_or(object_on_table == OBJECT_TO_INDEX["plate_pile"],
                                          object_on_table == OBJECT_TO_INDEX["plate"])

        # Agent can pick up the object if not restricted
        can_pick_this_object = jnp.logical_or(
            jnp.logical_and(picking_up_onion, can_pick_onions),
            jnp.logical_or(
                jnp.logical_and(picking_up_plate, can_pick_plates),
                jnp.logical_and(~picking_up_onion, ~picking_up_plate)  # Other objects (dishes) are always allowed
            )
        )

        successful_pickup = base_pickup_condition * can_pick_this_object
        successful_drop = is_table * table_is_empty * ~inv_is_empty
        successful_delivery = is_table * object_is_goal * holding_dish
        no_effect = jnp.logical_and(jnp.logical_and(~successful_pickup, ~successful_drop), ~successful_delivery)

        # Update object on table
        new_object_on_table = \
            no_effect * object_on_table \
            + successful_delivery * object_on_table \
            + successful_pickup * object_is_pile * object_on_table \
            + successful_pickup * object_is_pickable * OBJECT_TO_INDEX["wall"] \
            + successful_drop * object_in_inv

        # Update object in inventory
        new_object_in_inv = \
            no_effect * new_object_in_inv \
            + successful_delivery * OBJECT_TO_INDEX["empty"] \
            + successful_pickup * object_is_pickable * object_on_table \
            + successful_pickup * (object_on_table == OBJECT_TO_INDEX["plate_pile"]) * OBJECT_TO_INDEX["plate"] \
            + successful_pickup * (object_on_table == OBJECT_TO_INDEX["onion_pile"]) * OBJECT_TO_INDEX["onion"] \
            + successful_drop * OBJECT_TO_INDEX["empty"]
        if self.tomatoes:
            new_object_in_inv = new_object_in_inv \
                + successful_pickup * (object_on_table == OBJECT_TO_INDEX["tomato_pile"]) * OBJECT_TO_INDEX["tomato"]

        board_events = []
        if self.chopping:
            object_is_board = object_on_table == OBJECT_TO_INDEX["board"]
            board_item = maze_object_on_table[1].astype(jnp.int32)
            chops = maze_object_on_table[2].astype(jnp.int32)
            raw_item = jnp.where(object_in_inv == OBJECT_TO_INDEX["onion"], 1,
                                 jnp.where(object_in_inv == OBJECT_TO_INDEX["tomato"], 2, 0))
            board_place = object_is_board & (board_item == 0) & (raw_item > 0)
            board_chop = object_is_board & inv_is_empty & (board_item > 0) & (chops < self.chop_steps)
            board_take = object_is_board & inv_is_empty & (board_item > 0) & (chops >= self.chop_steps)
            new_object_in_inv = jnp.where(
                board_place, OBJECT_TO_INDEX["empty"],
                jnp.where(board_take, jnp.asarray(CHOPPED_BY_BOARD_ITEM)[board_item], new_object_in_inv))
            new_board_item = jnp.where(board_place, raw_item, jnp.where(board_take, 0, board_item))
            new_chops = jnp.where(board_place | board_take, 0, chops + board_chop)
            board_vec = jnp.array([OBJECT_TO_INDEX["board"], 0, 0], dtype=maze_map.dtype)
            board_vec = board_vec.at[1].set(new_board_item.astype(maze_map.dtype)).at[2].set(
                new_chops.astype(maze_map.dtype))
            board_events = [board_place, board_chop, board_take]

        # A drop is successful if the the agent was holding something and now it is not
        drop_occurred = (object_in_inv != OBJECT_TO_INDEX["empty"]) & (new_object_in_inv == OBJECT_TO_INDEX["empty"])
        # and if the new object on table is the same as the one in the inventory
        object_placed = new_object_on_table == object_in_inv
        # A drop is successful if both of the above are true and the conditions for a drop are met
        successfully_dropped_object = drop_occurred * object_placed * successful_drop
        shaped_reward += successfully_dropped_object * BASE_REW_SHAPING_PARAMS["DROP_COUNTER_REWARD"]

        # Apply inventory update
        has_picked_up_plate = successful_pickup * (new_object_in_inv == OBJECT_TO_INDEX["plate"])

        # number of plates in player hands < number ready/cooking/partially full pot
        num_plates_in_inv = jnp.sum(inventory == OBJECT_TO_INDEX["plate"])
        pot_loc_layer = jnp.array(maze_map[..., 0] == OBJECT_TO_INDEX["pot"], dtype=jnp.uint8)
        padded_map = maze_map[..., 2]
        num_notempty_pots = jnp.sum((padded_map != pot_empty_status) * pot_loc_layer)
        is_dish_pickup_useful = num_plates_in_inv < num_notempty_pots

        plate_loc_layer = (maze_map == OBJECT_TO_INDEX["plate"]).astype(jnp.uint8)
        no_plates_on_counters = jnp.sum(plate_loc_layer) == 0

        shaped_reward += no_plates_on_counters * has_picked_up_plate * is_dish_pickup_useful * BASE_REW_SHAPING_PARAMS[
            "PLATE_PICKUP_REWARD"]

        inventory = new_object_in_inv

        # Apply changes to maze
        new_pot_vec = OBJECT_INDEX_TO_VEC[new_object_on_table].at[-1].set(new_pot_status)
        if self.tomatoes:
            new_pot_vec = new_pot_vec.at[1].set(new_pot_tomatoes.astype(new_pot_vec.dtype))
        new_maze_object_on_table = \
            object_is_pot * new_pot_vec \
            + ~object_is_pot * ~object_is_agent * OBJECT_INDEX_TO_VEC[new_object_on_table] \
            + object_is_agent * maze_object_on_table

        if self.chopping:
            new_maze_object_on_table = jnp.where(object_is_board, board_vec, new_maze_object_on_table)

        maze_map = maze_map.at[fwd_pos[1], fwd_pos[0], :].set(new_maze_object_on_table)

        # Reward of 20 for a soup delivery
        reward = jnp.array(successful_delivery, dtype=float) * DELIVERY_REWARD
        onion_into_pot = case_1
        extra_events = []
        if self.tomatoes:
            reward = jnp.array(successful_delivery, dtype=float) * self.recipe_rewards[SOUP_TOMATOES[object_in_inv]]
            onion_into_pot = case_1 * holding_onion
            picking_up_tomato = (object_on_table == OBJECT_TO_INDEX["tomato_pile"]) | (
                object_on_table == OBJECT_TO_INDEX["tomato"])
            extra_events = [successful_pickup * picking_up_tomato, case_1 * holding_tomato]
        if self.order_mode:
            right_order = SOUP_TOMATOES[object_in_inv] == order
            reward = jnp.where(right_order, reward, successful_delivery * self.wrong_order_reward)
            extra_events.append(successful_delivery * right_order)
        extra_events += board_events
        events = jnp.stack([
            successful_pickup * picking_up_onion,
            onion_into_pot,
            has_picked_up_plate,
            case_2,
            successful_delivery,
            successfully_dropped_object,
            successful_pickup * object_is_pickable,
            *extra_events,
        ]).astype(jnp.float32)
        return maze_map, inventory, reward, shaped_reward, events

    def is_terminal(self, state: State) -> bool:
        """Check whether state is terminal."""
        done_steps = state.time >= self.max_steps
        return done_steps | state.terminal

    def get_eval_solved_rate_fn(self):
        def _fn(ep_stats):
            return ep_stats['return'] > 0

        return _fn

    @property
    def name(self) -> str:
        """Environment name."""
        return self.layout_name

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return len(self.action_set)

    def action_space(self, agent_id="") -> spaces.Discrete:
        """Action space of the environment. Agent_id not used since action_space is uniform for all agents"""
        return spaces.Discrete(
            len(self.action_set),
            dtype=jnp.uint32
        )

    def get_avail_actions(self, state) -> dict:
        """All actions are always available in Overcooked."""
        return {agent: jnp.ones(self.num_actions, dtype=jnp.float32) for agent in self.agents}

    def observation_space(self) -> spaces.Box:
        """Observation space of the environment."""
        return spaces.Box(0, 255, self.obs_shape)

    def unwrap_env_state(self, state):
        """Return the raw env state (identity for the base env)."""
        return state

    def state_space(self) -> spaces.Dict:
        """State space of the environment."""
        h = self.height
        w = self.width
        return spaces.Dict({
            "agent_pos": spaces.Box(0, max(w, h), (2,), dtype=jnp.uint32),
            "agent_dir": spaces.Discrete(4),
            "goal_pos": spaces.Box(0, max(w, h), (2,), dtype=jnp.uint32),
            "maze_map": spaces.Box(0, 255, (w, h, 3), dtype=jnp.uint32),
            "time": spaces.Discrete(self.max_steps),
            "terminal": spaces.Discrete(2),
        })
