from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

FLOOR: str = " "
WALL: str = "W"
GOAL: str = "X"
ONION_PILE: str = "O"
PLATE_PILE: str = "B"
POT: str = "P"
AGENT: str = "A"
TOMATO_PILE: str = "T"
CUTTING_BOARD: str = "C"

OBJECT_TO_INDEX = {
    "unseen": 0,
    "empty": 1,
    "wall": 2,
    "onion": 3,
    "onion_pile": 4,
    "plate": 5,
    "plate_pile": 6,
    "goal": 7,
    "pot": 8,
    "dish": 9,
    "agent": 10,
    # tomato recipes (only used when the layout has a tomato pile, see Overcooked's ``tomatoes`` option)
    "tomato": 11,
    "tomato_pile": 12,
    "dish_1t": 13,  # soup on a plate with 2 onions + 1 tomato ("dish" is the 3-onion soup)
    "dish_2t": 14,  # 1 onion + 2 tomatoes
    "dish_3t": 15,  # 3 tomatoes
    # chopping (only used when the layout has cutting boards, see Overcooked's ``chopping`` option)
    "board": 16,  # maze channel 1: item on the board (0 none, 1 onion, 2 tomato), channel 2: chops so far
    "onion_chopped": 17,
    "tomato_chopped": 18,
}

# Items a cutting board can hold (maze channel 1 of a board tile) and what they become when chopped
BOARD_ITEMS = ("none", "onion", "tomato")
CHOPPED_BY_BOARD_ITEM = (OBJECT_TO_INDEX["empty"], OBJECT_TO_INDEX["onion_chopped"], OBJECT_TO_INDEX["tomato_chopped"])

# Soups are 3 ingredients; a recipe is identified by its number of tomatoes (0..3)
NUM_RECIPES = 4
RECIPE_NAMES = ("3o", "2o1t", "1o2t", "3t")
DISH_BY_TOMATOES = (OBJECT_TO_INDEX["dish"], OBJECT_TO_INDEX["dish_1t"], OBJECT_TO_INDEX["dish_2t"],
                    OBJECT_TO_INDEX["dish_3t"])

COLORS = {
    'red': np.array([255, 0, 0]),
    'green': np.array([0, 255, 0]),
    'blue': np.array([0, 0, 255]),
    'purple': np.array([112, 39, 195]),
    'yellow': np.array([255, 255, 0]),
    'grey': np.array([100, 100, 100]),
    'white': np.array([255, 255, 255]),
    'black': np.array([25, 25, 25]),
    'orange': np.array([230, 180, 0]),
}

COLOR_TO_INDEX = {
    'red': 0,
    'green': 1,
    'blue': 2,
    'purple': 3,
    'yellow': 4,
    'grey': 5,
    'white': 6,
    'black': 7,
    'orange': 8,
}

OBJECT_INDEX_TO_VEC = jnp.array([
    jnp.array([OBJECT_TO_INDEX['unseen'], 0, 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['empty'], 0, 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['wall'], COLOR_TO_INDEX['grey'], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['onion'], COLOR_TO_INDEX["yellow"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['onion_pile'], COLOR_TO_INDEX["yellow"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['plate'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['plate_pile'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['goal'], COLOR_TO_INDEX['green'], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['pot'], COLOR_TO_INDEX['black'], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['dish'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['agent'], COLOR_TO_INDEX['red'], 0], dtype=jnp.uint8),  # Default color and direction
    jnp.array([OBJECT_TO_INDEX['tomato'], COLOR_TO_INDEX["red"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['tomato_pile'], COLOR_TO_INDEX["red"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['dish_1t'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['dish_2t'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['dish_3t'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['board'], COLOR_TO_INDEX["orange"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['onion_chopped'], COLOR_TO_INDEX["yellow"], 0], dtype=jnp.uint8),
    jnp.array([OBJECT_TO_INDEX['tomato_chopped'], COLOR_TO_INDEX["red"], 0], dtype=jnp.uint8),
])

# Per object index: is it a soup on a plate, and how many tomatoes the soup holds
IS_DISH = jnp.zeros(len(OBJECT_TO_INDEX), bool).at[jnp.array(DISH_BY_TOMATOES)].set(True)
SOUP_TOMATOES = jnp.zeros(len(OBJECT_TO_INDEX), jnp.int32).at[jnp.array(DISH_BY_TOMATOES)].set(jnp.arange(NUM_RECIPES))

# Map of agent direction indices to vectors
DIR_TO_VEC = jnp.array([
    # Pointing right (positive X)
    (0, -1),  # NORTH
    (0, 1),  # SOUTH
    (1, 0),  # EAST
    (-1, 0),  # WEST
], dtype=jnp.int8)

EVENT_NAMES = (
    "onion_pickups",
    "onions_into_pot",
    "plate_pickups",
    "soup_pickups",
    "deliveries",
    "counter_drops",
    "counter_pickups",
)
# Appended to EVENT_NAMES when tomatoes are enabled
TOMATO_EVENT_NAMES = (
    "tomato_pickups",
    "tomatoes_into_pot",
)
# Appended (after TOMATO_EVENT_NAMES) in order mode: deliveries of the ordered recipe
ORDER_EVENT_NAMES = (
    "order_deliveries",
)
# Appended last when chopping is enabled
CHOP_EVENT_NAMES = (
    "board_placements",  # raw ingredient put on a cutting board
    "chops",
    "chopped_pickups",  # chopped ingredient taken off a board
)


def make_overcooked_map(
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
        num_agents=2,
        tomato_pile_pos=None,
        board_pos=None):
    agent_pos = agent_pos[:num_agents]
    agent_dir_idx = agent_dir_idx[:num_agents]

    # Expand maze map to H x W x C
    empty = jnp.array([OBJECT_TO_INDEX['empty'], 0, 0], dtype=jnp.uint8)
    wall = jnp.array([OBJECT_TO_INDEX['wall'], COLOR_TO_INDEX['grey'], 0], dtype=jnp.uint8)
    maze_map = jnp.array(jnp.expand_dims(wall_map, -1), dtype=jnp.uint8)
    maze_map = jnp.where(maze_map > 0, wall, empty)

    # Add agents
    def _get_agent_updates(agent_dir_idx, agent_pos, agent_idx):
        agent = jnp.array([OBJECT_TO_INDEX['agent'], COLOR_TO_INDEX['red'] + agent_idx * 2, agent_dir_idx],
                          dtype=jnp.uint8)
        agent_x, agent_y = agent_pos
        return agent_x, agent_y, agent

    agent_x_vec, agent_y_vec, agent_vec = jax.vmap(_get_agent_updates, in_axes=(0, 0, 0))(agent_dir_idx, agent_pos,
                                                                                          jnp.arange(num_agents))
    maze_map = maze_map.at[agent_y_vec, agent_x_vec, :].set(agent_vec)

    # masked single-pixel scatter
    def masked_set(maze, xy, val, m):
        y, x = xy[1], xy[0]
        return jax.lax.cond(
            m,
            lambda _: maze.at[y, x, :].set(val),
            lambda _: maze,
            operand=None
        )

    # Add goals
    goal_vec = jnp.array([OBJECT_TO_INDEX['goal'], COLOR_TO_INDEX['green'], 0], dtype=jnp.uint8)
    def _set_goal(carry, i):
        return masked_set(carry, goal_pos[i], goal_vec, goal_mask[i]), None
    maze_map, _ = jax.lax.scan(_set_goal, maze_map, jnp.arange(goal_pos.shape[0]))

    # Add onions
    onion_x = onion_pile_pos[:, 0]
    onion_y = onion_pile_pos[:, 1]
    onion_pile = jnp.array([OBJECT_TO_INDEX['onion_pile'], COLOR_TO_INDEX["yellow"], 0], dtype=jnp.uint8)
    maze_map = maze_map.at[onion_y, onion_x, :].set(onion_pile)

    # Add plates
    plate_x = plate_pile_pos[:, 0]
    plate_y = plate_pile_pos[:, 1]
    plate_pile = jnp.array([OBJECT_TO_INDEX['plate_pile'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8)
    maze_map = maze_map.at[plate_y, plate_x, :].set(plate_pile)

    if tomato_pile_pos is not None and len(tomato_pile_pos) > 0:
        tomato_pile = jnp.array([OBJECT_TO_INDEX['tomato_pile'], COLOR_TO_INDEX["red"], 0], dtype=jnp.uint8)
        maze_map = maze_map.at[tomato_pile_pos[:, 1], tomato_pile_pos[:, 0], :].set(tomato_pile)

    if board_pos is not None and len(board_pos) > 0:
        board = jnp.array([OBJECT_TO_INDEX['board'], 0, 0], dtype=jnp.uint8)  # empty board, no chops
        maze_map = maze_map.at[board_pos[:, 1], board_pos[:, 0], :].set(board)

    # Add pots
    def _set_pot(carry, i):
        pot_vec = jnp.array([OBJECT_TO_INDEX['pot'], COLOR_TO_INDEX["black"], pot_status[i]], dtype=jnp.uint8)
        return masked_set(carry, pot_pos[i], pot_vec, pot_mask[i]), None
    maze_map, _ = jax.lax.scan(_set_pot, maze_map, jnp.arange(pot_pos.shape[0]))

    if len(onion_pos) > 0:
        onion_x = onion_pos[:, 0]
        onion_y = onion_pos[:, 1]
        onion = jnp.array([OBJECT_TO_INDEX['onion'], COLOR_TO_INDEX["yellow"], 0], dtype=jnp.uint8)
        maze_map = maze_map.at[onion_y, onion_x, :].set(onion)
    if len(plate_pos) > 0:
        plate_x = plate_pos[:, 0]
        plate_y = plate_pos[:, 1]
        plate = jnp.array([OBJECT_TO_INDEX['plate'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8)
        maze_map = maze_map.at[plate_y, plate_x, :].set(plate)
    if len(dish_pos) > 0:
        dish_x = dish_pos[:, 0]
        dish_y = dish_pos[:, 1]
        dish = jnp.array([OBJECT_TO_INDEX['dish'], COLOR_TO_INDEX["white"], 0], dtype=jnp.uint8)
        maze_map = maze_map.at[dish_y, dish_x, :].set(dish)

    return maze_map
