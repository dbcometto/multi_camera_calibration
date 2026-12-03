"""Step 4: Camera offsets. One clock offset per camera that Step 3's pair offsets agree on.

Each scanned camera pair (i, j) gives a vote curve over its pair offset delta = s_j - s_i
(frames). Weak pairs can peak at the wrong offset, often with the true one a close second, so
the offsets come from RANSAC scored on the whole curves:

1. A hypothesis is a random spanning tree of the pairs at their top peaks: just enough pairs
   to fix every camera's offset, with s = 0 for the reference (the first camera).
2. Its score is the sum over every pair of the pair's normalized votes at the offset the
   hypothesis implies. A pair whose true peak was narrowly beaten still adds nearly its full
   strength, and a pair that is wrong everywhere adds only its floor.
3. Coordinate ascent on the same score from the best hypothesis: each camera in turn moves to
   its best offset on the pair grid, the others held, until none moves. This covers a camera
   whose every top peak is wrong, which no tree of top peaks places correctly.
4. The result picks, for each pair, the candidate peak nearest the offset it implies, if
   within AGREEMENT_TOLERANCE; other pairs are rejected. Weighted least squares on the picked
   peaks (weights: each peak's strength) gives the offsets.

Offsets are in frames (s_c x fps) until OffsetSolution.offsets (s).
"""
from dataclasses import dataclass

import numpy as np

from temporal.timing_pipeline.step3_association.association import PairOffset


#========================================#
# CONFIG
#========================================#

AGREEMENT_TOLERANCE = 2.0       # frames; whole-frame peaks, so rounding stacks over a tree's links
N_HYPOTHESES = 500              # random spanning trees; at 20% bad pairs and 12 cameras, P(no clean tree) ~ 1e-20
RANSAC_SEED = 0
REJECTED = -1                   # PairFit.rank of a pair with no candidate peak near the solution







#========================================#
# DATA
#========================================#

@dataclass(frozen=True)
class OffsetSettings:
    """Every setting of the offset solve. Defaults are CONFIG."""
    agreement_tolerance: float = AGREEMENT_TOLERANCE    # frames
    n_hypotheses: int = N_HYPOTHESES
    seed: int = RANSAC_SEED


@dataclass
class PairFit:
    """One camera pair's part in the solution."""
    peak: int                           # frames, the candidate peak used (the top peak if rejected)
    rank: int                           # its index among the pair's candidate peaks (0 = top); REJECTED if none agrees
    strength: float                     # that peak's votes / mean votes; its weight in the refit
    curve_score: float                  # the pair's votes / mean votes at the solution's implied offset
    residual: float                     # frames, peak - (s_j - s_i) at the solution

    @property
    def kept(self) -> bool:
        """True if the pair is in the refit."""
        return self.rank != REJECTED


@dataclass
class OffsetSolution:
    """Every camera's offset, and how each pair fits it."""
    cams: list[str]                     # the first is the reference (s = 0)
    fps: float                          # frames/s
    offsets_frames: dict[str, float]    # frames; NaN = not tied to the reference by kept pairs
    pairs: dict[tuple[str, str], PairFit]
    ransac_offsets: dict[str, float]    # frames, the best spanning tree's (where the ascent started)
    ransac_score: float                 # its summed curve score
    score: float                        # summed curve score after the ascent

    @property
    def offsets(self) -> dict[str, float]:
        """Every camera's offset s (s), relative to the reference."""
        return {cam: offset / self.fps for cam, offset in self.offsets_frames.items()}







#========================================#
# PIECES
#========================================#

def _linked(start: str, pairs: list[tuple[str, str]]) -> set[str]:
    """Cameras joined to start through the pairs (a graph walk)."""
    linked, frontier = {start}, [start]
    while frontier:
        cam = frontier.pop()
        neighbours = [cam_j if cam_i == cam else cam_i for cam_i, cam_j in pairs if cam in (cam_i, cam_j)]
        new = [neighbour for neighbour in neighbours if neighbour not in linked]
        linked.update(new)
        frontier.extend(new)
    return linked


def fit_offsets(cams: list[str], deltas: dict[tuple[str, str], float],
                weights: dict[tuple[str, str], float] | None = None) -> dict[str, float]:
    """Weighted least squares for each camera's offset (frames) from pair offsets delta = s_j - s_i.

    cams: the first is the reference (s = 0). Cameras the pairs do not join to the reference
    get NaN, rather than a guess. weights: per pair (None = equal).
    """
    linked = _linked(cams[0], list(deltas))
    solved = [cam for cam in cams[1:] if cam in linked]
    offsets = {cam: np.nan for cam in cams}
    offsets[cams[0]] = 0.0
    if solved:
        # One row per pair joined to the reference: +1 at j, -1 at i (the reference has no column)
        column = {cam: index for index, cam in enumerate(solved)}
        pairs = [pair for pair in deltas if pair[0] in linked]
        design = np.zeros((len(pairs), len(solved)))
        for row, (cam_i, cam_j) in enumerate(pairs):
            if cam_j in column:
                design[row, column[cam_j]] = 1.0
            if cam_i in column:
                design[row, column[cam_i]] = -1.0
        target = np.array([deltas[pair] for pair in pairs])                     # frames
        root_weight = np.sqrt([1.0 if weights is None else weights[pair] for pair in pairs])
        solution = np.linalg.lstsq(design * root_weight[:, None], target * root_weight, rcond=None)[0]
        offsets.update(zip(solved, solution.tolist()))
    return offsets


def _root(parent: dict[str, str], cam: str) -> str:
    """The camera that names cam's group (union-find)."""
    while parent[cam] != cam:
        cam = parent[cam]
    return cam


def _random_spanning_tree(pairs: list[tuple[str, str]], cams: list[str],
                          rng: np.random.Generator) -> list[tuple[str, str]]:
    """The pairs, shuffled, that join a new camera group each (Kruskal); a forest if the pairs leave gaps."""
    parent = {cam: cam for cam in cams}
    tree = []
    for index in rng.permutation(len(pairs)):
        root_i, root_j = _root(parent, pairs[index][0]), _root(parent, pairs[index][1])
        if root_i != root_j:
            parent[root_i] = root_j
            tree.append(pairs[index])
    return tree


def _implied(offsets: dict[str, float], pair: tuple[str, str]) -> float:
    """The pair offset s_j - s_i (frames) a set of camera offsets implies."""
    return offsets[pair[1]] - offsets[pair[0]]


def curve_score(result: PairOffset, delta: float | np.ndarray) -> float | np.ndarray:
    """The pair's votes / mean votes at pair offset(s) delta (frames), interpolated; 0 outside the grid or with no votes.

    NaN where delta is NaN (a camera not solved).
    """
    return np.interp(delta, result.offsets, np.nan_to_num(result.normalized_votes), left=0.0, right=0.0)


def score_offsets(results: dict[tuple[str, str], PairOffset], offsets: dict[str, float]) -> float:
    """Summed curve score of every pair at the offsets (frames); unsolved cameras' pairs add nothing.

    NOTE: the chance floor (about 1 per pair) is not subtracted: every pair adds it to every hypothesis
    """
    return float(np.nansum([curve_score(result, _implied(offsets, pair)) for pair, result in results.items()]))


def camera_scores(results: dict[tuple[str, str], PairOffset], offsets: dict[str, float], cam: str,
                  trial_offsets: np.ndarray) -> np.ndarray:
    """Summed curve score of cam's own pairs with cam moved to each trial offset (frames), the others held.

    The other pairs do not depend on cam, so the whole score differs from this by a constant.
    """
    scores = np.zeros(len(trial_offsets))
    for (cam_i, cam_j), result in results.items():
        if cam == cam_j:
            scores += np.nan_to_num(curve_score(result, trial_offsets - offsets[cam_i]))     # s_j - s_i, frames
        elif cam == cam_i:
            scores += np.nan_to_num(curve_score(result, offsets[cam_j] - trial_offsets))
    return scores


def _ascend(results: dict[tuple[str, str], PairOffset], offsets: dict[str, float], cams: list[str],
            trial_offsets: np.ndarray) -> dict[str, float]:
    """Coordinate ascent: each camera after the reference moves to its best trial offset while that
    scores strictly higher, until a pass moves none (the score only rises over a finite grid, so it ends)."""
    offsets = dict(offsets)
    moved = True
    while moved:
        moved = False
        for cam in cams[1:]:
            if np.isfinite(offsets[cam]):
                scores = camera_scores(results, offsets, cam, trial_offsets)
                current = camera_scores(results, offsets, cam, np.array([offsets[cam]]))[0]
                if np.max(scores) > current:
                    offsets[cam] = float(trial_offsets[np.argmax(scores)])
                    moved = True
    return offsets







#========================================#
# SOLVE
#========================================#

def solve_offsets(results: dict[tuple[str, str], PairOffset], cams: list[str],
                  settings: OffsetSettings = OffsetSettings()) -> OffsetSolution:
    """RANSAC over spanning trees of top peaks, scored on the whole vote curves, coordinate ascent, then a weighted refit.

    results: Step 3's scans of pairs among cams; cams: the first is the reference (s = 0).
    """
    rng = np.random.default_rng(settings.seed)
    candidates = {pair: result.candidate_peaks() for pair, result in results.items()}
    voted = [pair for pair, result in results.items() if result.strength > 0]   # a pair with no votes says nothing
    top_peaks = {pair: float(candidates[pair][0][0]) for pair in voted}         # frames

    # RANSAC: the tree whose implied offsets score highest over every pair's curve
    # NOTE: trees use top peaks only; the curve score rescues near-misses as long as each camera has
    # a good pair, and the ascent below covers a camera whose every top peak is wrong
    ransac_offsets, ransac_score = fit_offsets(cams, {}), -np.inf
    for _ in range(settings.n_hypotheses):
        tree = _random_spanning_tree(voted, cams, rng)
        offsets = fit_offsets(cams, {pair: top_peaks[pair] for pair in tree})
        score = score_offsets(results, offsets)
        if score > ransac_score:
            ransac_offsets, ransac_score = offsets, score

    # Coordinate ascent on the same score, over the pair grid (trees of whole-frame peaks give whole frames)
    trial_offsets = next(iter(results.values())).offsets if results else np.zeros(1)        # frames
    best_offsets = _ascend(results, ransac_offsets, cams, trial_offsets)

    # Each pair's candidate peak nearest the ascent's result, if close enough (NaN distances never are)
    ranks = {}
    for pair in voted:
        distance = np.abs(candidates[pair][0] - _implied(best_offsets, pair))   # frames
        if np.min(distance) <= settings.agreement_tolerance:
            ranks[pair] = int(np.argmin(distance))

    # Refit on the picked peaks, each weighted by its own strength
    deltas = {pair: float(candidates[pair][0][rank]) for pair, rank in ranks.items()}
    weights = {pair: float(candidates[pair][1][rank]) for pair, rank in ranks.items()}
    offsets = fit_offsets(cams, deltas, weights)

    fits = {}
    for pair, result in results.items():
        rank = ranks.get(pair, REJECTED)
        peaks, strengths = candidates[pair]
        used = max(rank, 0)
        implied = _implied(offsets, pair)
        fits[pair] = PairFit(peak=int(peaks[used]), rank=rank, strength=float(strengths[used]),
                             curve_score=float(curve_score(result, implied)), residual=float(peaks[used] - implied))
    fps = next(iter(results.values())).fps if results else np.nan
    return OffsetSolution(cams=list(cams), fps=fps, offsets_frames=offsets, pairs=fits,
                          ransac_offsets=ransac_offsets, ransac_score=ransac_score,
                          score=score_offsets(results, best_offsets))
