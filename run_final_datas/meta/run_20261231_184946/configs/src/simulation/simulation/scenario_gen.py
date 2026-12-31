"""Deterministic random-scenario generator with fixed-in-advance ranges for fair evaluation.

Debug seeds (0..4) and final evaluation seeds (100..109) are strictly disjoint.
Includes neutral cases where lane memory is NOT needed (no occlusion, wide lane, no obstacle).
"""

from dataclasses import dataclass
import random
from typing import Optional, Tuple

DEBUG_SEEDS = range(0, 5)
FINAL_SEEDS = range(100, 110)

# Fixed-in-advance parameter ranges (asphalt corridor y in [-2.51, +2.48] m on straight x in [0, 8])
RANGES = {
    'goal_x_m': (6.0, 7.5),
    'obs_x_m': (2.8, 4.2),
    'obs_len_x_m': (0.6, 1.0),
    'obs_gap_m': (1.05, 2.20),       # gap between right edge of obs and asphalt right edge (-2.51 m)
    'occlude_start_x_m': (1.0, 2.0),
    'occlude_len_m': (1.2, 3.2),     # kept < max_blind_stop_dist_m (4.0 m)
    'clutter_count': (0, 32),        # 0 = clean, 32 = exceeds K_max=30 budget
    'p_no_occlusion': 0.25,          # cases where memory is not needed
    'p_no_obstacle': 0.25,           # cases where wide lane leaves obstacle-free corridor
}

RIGHT_EDGE_Y = -2.51
LEFT_EDGE_Y = 2.48


@dataclass(frozen=True)
class RandomScenario:
    seed: int
    split: str                       # 'debug' | 'final' | 'custom'
    start: Tuple[float, float, float]
    goal: Tuple[float, float]
    obs_box: Optional[Tuple[float, float, float, float, float]]  # (x, y, lx, ly, lz)
    occlude_side: str                # 'none' | 'right' | 'left'
    occlude_start_x: float
    occlude_len_m: float
    clutter_count: int
    memory_needed_expected: bool


def classify_seed(seed: int) -> str:
    if seed in DEBUG_SEEDS:
        return 'debug'
    if seed in FINAL_SEEDS:
        return 'final'
    return 'custom'


def generate_scenario(seed: int, allow_final: bool = False) -> RandomScenario:
    """Generate a reproducible scenario from a seed; blocks accidental final-seed use in debug."""
    split = classify_seed(int(seed))
    if split == 'final' and not allow_final:
        raise ValueError(
            f'Seed {seed} is reserved for FINAL evaluation (100..109). '
            'Pass allow_final=True only after evaluation_protocol.md is approved.'
        )

    rng = random.Random(10_000 + int(seed))
    goal_x = round(rng.uniform(*RANGES['goal_x_m']), 3)
    start_y = round(rng.uniform(-1.3, 0.3), 3)
    goal_y = round(rng.uniform(-1.5, -0.2), 3)

    no_obs = rng.random() < RANGES['p_no_obstacle']
    obs_box: Optional[Tuple[float, float, float, float, float]] = None
    gap_m = LEFT_EDGE_Y - RIGHT_EDGE_Y
    if not no_obs:
        obs_x = round(rng.uniform(*RANGES['obs_x_m']), 3)
        obs_lx = round(rng.uniform(*RANGES['obs_len_x_m']), 3)
        gap_m = round(rng.uniform(*RANGES['obs_gap_m']), 3)
        obs_ymin = RIGHT_EDGE_Y + gap_m
        obs_ymax = LEFT_EDGE_Y + 0.30
        obs_ly = round(obs_ymax - obs_ymin, 3)
        obs_yc = round(0.5 * (obs_ymin + obs_ymax), 3)
        obs_box = (obs_x, obs_yc, obs_lx, obs_ly, 0.6)

    no_occ = rng.random() < RANGES['p_no_occlusion']
    if no_occ:
        occlude_side = 'none'
        occ_start = 0.0
        occ_len = 0.0
    else:
        occlude_side = 'right'
        occ_start = round(rng.uniform(*RANGES['occlude_start_x_m']), 3)
        occ_len = round(rng.uniform(*RANGES['occlude_len_m']), 3)

    clutter_choices = (0, 0, 16, 32)
    clutter_count = rng.choice(clutter_choices)
    # Heuristic tag only (never fed to the robot policy!)
    memory_needed = (occlude_side != 'none') and (not no_obs) and (gap_m <= 1.50)

    return RandomScenario(
        seed=int(seed),
        split=split,
        start=(0.0, start_y, 0.0),
        goal=(goal_x, goal_y),
        obs_box=obs_box,
        occlude_side=occlude_side,
        occlude_start_x=occ_start,
        occlude_len_m=occ_len,
        clutter_count=clutter_count,
        memory_needed_expected=memory_needed,
    )
