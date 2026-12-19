"""shared.methods.spatial — who can reach care, and where should the next site go? Travel times on a grid, the two-step
floating catchment score, the effect of one more site, and an evacuation clock (module 28, Spatial Access, 28.03.01).

Conventions: `minutes` is an (areas, places) table of one-way travel times; in this module every area is also a possible
place for a site, so it is square. `people` is residents per area, `supply` is clinicians per area (0 where there is no
site), `reach` is the longest time that still counts, in the units of `minutes`; a time equal to it counts. Scores are
clinicians per person."""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.stats import norm

__all__ = ["travel_minutes", "evacuation_minutes", "floating_catchment", "place_site", "expected_left_out"]

_TOL = 1e-9     # a time that equals the reach, give or take rounding, is within it


def travel_minutes(rows, cols, per_cell: float = 9.0, floor: float = 2.0, slow=None) -> np.ndarray:
    """Minutes from every area to every other, over open ground or with some areas slower to cross.

    🗣️ Plain: lay a ruler between two places on the map and turn the distance into minutes. Where the ground is slow, the
    part of the line that crosses it takes longer, and the driver may go round if that is quicker.
    💻 Developer: straight-line distance × per_cell × the average of `slow` (1 = normal, 2 = half speed) over 40 points on the
    line; then scipy's shortest_path lets a journey break at any area's centre; then nothing is quicker than `floor`.
    O(40·n²) time for the lines and O(n³) for the routes; O(n²) memory kept.
    🔬 Technical: t_ik = max(floor, min over routes of Σ c·‖x_u − x_v‖·s̄_uv), with s̄_uv the mean slowness on segment uv,
    approximated at 40 midpoints. With s ≡ 1 the triangle inequality makes the straight line the best route, so `slow=None`
    skips the search. Routes bend only at area centres, so slow-ground times are upper bounds on the true quickest time.

    Hand-derived: three areas in a row, the middle one at half speed: the two-cell trip spends half its length there, so it
    takes 9·(1 + 1·2) = 27 minutes, not 18.
    """
    r, c = np.asarray(rows, float), np.asarray(cols, float)
    line = np.hypot(r[:, None] - r, c[:, None] - c) * per_cell
    if slow is not None:
        ri, ci, slow = r.astype(int), c.astype(int), np.asarray(slow, float)
        if slow.shape != r.shape or slow.min() <= 0:
            raise ValueError("slow needs one positive factor for each area")
        ground = np.ones((ri.max() + 1, ci.max() + 1))
        ground[ri, ci] = slow
        s = ((np.arange(40) + 0.5) / 40)[:, None, None]
        at = ground[np.rint(r[:, None] + s * (r - r[:, None])).astype(int), np.rint(c[:, None] + s * (c - c[:, None])).astype(int)]
        line = shortest_path(line * at.mean(0))
    return np.maximum(line, floor)


def evacuation_minutes(one_way, launch: float = 10.0, load: float = 10.0, earlier=()) -> np.ndarray:
    """Minutes from the call to arrival at the site, for a casualty fetched by a vehicle that may have other runs to do first.

    🗣️ Plain: the clock does not start when the ambulance reaches you. It runs while the crew gets moving, drives out, loads
    you and drives back. If the vehicle is fetching someone else first, it runs for the whole of that trip too, so how long
    you wait depends on how far away they were.
    💻 Developer: launch + Σ over earlier runs of (2·drive + load) + 2·one_way + load, elementwise in one_way; `earlier` lists
    the one-way drives already made, () for a first run.
    🔬 Technical: run r arrives at ℓ + Σ_{s≤r}(2t_s + q), for one vehicle kept at the site, one casualty a run, the same launch
    time ℓ and loading time q everywhere and no time spent unloading. On a first run {clock ≤ C} = {t ≤ (C − ℓ − q)/2}: a
    shorter reach and nothing more. On run r it is {t_r ≤ (C − ℓ − rq)/2 − Σ_{s<r} t_s}, a reach only once the earlier drives
    are fixed. Delays that differ by place change the geometry as well.

    Hand-derived: 15 minutes away, 10 to launch and 10 to load: 10 + 15 + 10 + 15 = 50. After an earlier casualty 5 minutes
    away, that trip's 5 + 10 + 5 = 20 comes first: 70.
    """
    earlier = np.atleast_1d(np.asarray(earlier, float))
    if earlier.size and earlier.min() < 0:
        raise ValueError("earlier drives cannot be negative")
    return launch + float((2 * earlier + load).sum()) + 2 * np.asarray(one_way, float) + load


def floating_catchment(minutes, supply, people, reach: float) -> dict:
    """The two-step floating catchment score: clinicians per person, counting only what is within reach.

    🗣️ Plain: step one, at each site: share its clinicians among everyone who lives within reach. Step two, at each home: add
    up the shares from every site within reach. A home with no site in reach scores nothing.
    💻 Developer: w = minutes ≤ reach; ratio = supply / (people @ w); score = w @ ratio. O(n·m) time and memory. A site with
    nobody in reach gets ratio 0. Returns access (per area), ratio and in_reach (per place), left_out (people scoring 0).
    🔬 Technical: A_i = Σ_j w_ij S_j / Σ_k P_k w_kj with w_ij = 1[t_ij ≤ d0] (Luo and Wang 2003, eq. 4), the gravity model of
    access with travel time recoded as in or out. Σ_i P_i A_i = Σ_j S_j over sites with anyone in reach, so the
    population-weighted mean is the overall clinician-to-person ratio at every d0.

    Hand-derived: Luo and Wang's Figure 3, one person a tract: 8 tracts reach physician a, 4 reach b and one of them reaches
    both: 1/8 for a alone, 1/4 for b alone and 3/8 for both.
    """
    w = np.asarray(minutes, float) <= reach + _TOL
    people, supply = np.asarray(people, float), np.asarray(supply, float)
    near = people @ w
    ratio = np.divide(supply, near, out=np.zeros_like(near), where=near > 0)
    access = w @ ratio
    return {"access": access, "ratio": ratio, "in_reach": near, "left_out": float(people[~w[:, supply > 0].any(1)].sum())}


def place_site(minutes, supply, people, reach: float, staff: float) -> dict:
    """Try one new site in every area that has none, and score the map each time.

    🗣️ Plain: put the new site on each empty square in turn and look at the whole map again. Nobody's score ever falls, since
    the new clinicians are extra; the question is whose rises, and who is still left with nothing.
    💻 Developer: score_after[:, c] = score + w[:, c]·staff/(people @ w)[c]; one matrix operation, O(n²) time and memory.
    Returns sites (area numbers), access (areas × sites), lowest (the worst area's score), left_out (people) and in_reach.
    🔬 Technical: adding supply s at c adds s·w_ic/Σ_k P_k w_kc to A_i and changes no other ratio. So among the sites that
    reach area i, the one that raises A_i most is the one with the fewest people in its catchment.

    Hand-derived: ten people at 0, 10 and 20 minutes along a road, reach 10, one clinician at 0: scores 1/20, 1/20 and 0.
    A second clinician in the middle (30 in reach) gives 1/20 + 1/30, 1/20 + 1/30, 1/30; at the far end (20 in reach) 1/20, 1/10, 1/20.
    """
    supply, people = np.asarray(supply, float), np.asarray(people, float)
    now = floating_catchment(minutes, supply, people, reach)
    sites = np.flatnonzero(supply == 0)
    w = np.asarray(minutes, float)[:, sites] <= reach + _TOL
    near = people @ w
    after = now["access"][:, None] + w * np.divide(staff, near, out=np.zeros_like(near), where=near > 0)
    covered = (np.asarray(minutes, float)[:, supply > 0] <= reach + _TOL).any(1)
    left = (people[:, None] * ~(covered[:, None] | w)).sum(0)
    return {"sites": sites, "access": after, "lowest": after.min(0), "left_out": left, "in_reach": near}


def expected_left_out(minutes, supply, people, reach: float, error: float) -> np.ndarray:
    """People left out of reach on average, for each possible new site, when every travel time is only roughly known.

    🗣️ Plain: a home 29 minutes away counts as inside a 30-minute line, but on a slow day it is not. Give each home the chance
    that at least one site really is within the line, and add up the people by the chance that none is.
    💻 Developer: miss = Φ((minutes − reach)/error); (people × the product of miss over today's sites) @ miss for each place
    without one. Same order as place_site's `sites`. O(n²) time and memory.
    🔬 Technical: with t_ij = t̂_ij + ε_ij and ε_ij independent N(0, σ²), E[left out | site c] = Σ_i P_i Π_{j ∈ J ∪ {c}} Φ((t̂_ij − d0)/σ).
    Independence is the strong assumption: one blocked road or one bad night moves many times together. No floor on times is
    applied, which matters only if d0 is within a few σ of it.

    Hand-derived: 100 people exactly on the line from today's site and from the new one: each is missed with chance 1/2, so 25
    are left out on average, though the map, which counts a time equal to the reach, says 0.
    """
    supply = np.asarray(supply, float)
    if error <= 0:
        raise ValueError("error must be above 0 minutes")
    miss = norm.cdf((np.asarray(minutes, float) - reach) / error)
    return (np.asarray(people, float) * miss[:, supply > 0].prod(1)) @ miss[:, supply == 0]
