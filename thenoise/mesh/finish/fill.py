"""Bridging the openings a cut leaves, up to the size a request names: nothing upstream
fills them, since a voxel where the decoder predicted no crossing simply has no face."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..extract import Mesh

logger = logging.getLogger(__name__)

#: A rim needs three positions to bound anything.
MINIMUM_RIM = 3


def fill_holes(mesh: Mesh, limit: float) -> Mesh:
    """``mesh`` with every opening narrower than ``limit`` times its widest span bridged.

    A bridge reuses its rim's positions, so it takes the colours the rim was painted with
    and no new vertex is ever written. A rim that will not lie flat without crossing itself
    is left open rather than guessed at.
    """
    if limit <= 0.0 or mesh.is_empty:
        return mesh
    rims = open_rims(mesh)
    if not rims:
        return mesh
    widest = _span(mesh.vertices)
    added: List[Sequence[int]] = []
    closed = 0
    for rim in rims:
        if _span(mesh.vertices[list(rim)]) > limit * widest:
            continue
        bridge = _bridge(mesh, rim)
        if bridge:
            closed += 1
            added.extend(bridge)
    if not added:
        return mesh
    caps = mesh.faces.new_tensor(added)
    logger.info("closed %d of %d openings with %d triangles", closed, len(rims), len(added))
    return Mesh(mesh.vertices, torch.cat([mesh.faces, caps]), mesh.colors)


def open_rims(mesh: Mesh) -> List[List[int]]:
    """Every opening as its rim, walked the way the faces around it run.

    The rim is the boundary of the surface as a chain: an edge is counted for each face that
    runs it one way and against each that runs it the other, and what is left over bounds an
    opening. Counting it that way is what keeps the walk whole. A lattice mesh puts three or
    four faces along an edge often enough - a fifth of a million times on a mesh of two
    million - and an edge counted without its direction then reads as interior, which tears
    the rim into paths with open ends.
    """
    count = mesh.vertices.shape[0]
    faces = mesh.faces
    directed = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    values, times = torch.unique(directed[:, 0] * count + directed[:, 1], return_counts=True)
    one, two = values // count, values % count
    reverse = two * count + one
    back = torch.searchsorted(values, reverse)
    within = back < values.shape[0]
    answered = torch.zeros(values.shape[0], dtype=torch.bool)
    answered[within] = values[back[within]] == reverse[within]
    held = torch.zeros_like(times)
    held[answered] = times[back[answered]]
    left = times - held
    if not bool((left > 0).any()):
        return []
    rim_edges = torch.stack([one, two], dim=1)[left > 0]
    rim_edges = rim_edges.repeat_interleave(left[left > 0], dim=0)

    following: Dict[int, List[int]] = {}
    for one, two in rim_edges.tolist():
        following.setdefault(one, []).append(two)

    rims = []
    for start in list(following):
        while following.get(start):
            rims.extend(_walk(start, following))
    return [one for one in rims if len(one) >= MINIMUM_RIM]


def _walk(start: int, following: Dict[int, List[int]]) -> List[List[int]]:
    """The closed walks out of ``start``, taking the rim edges as they come and consuming
    them, so that whatever the caller walks next finds fewer left.

    Coming back to a position the walk already stood on closes the loop from there and lets
    the part before it carry on. Two openings meeting at one position are therefore capped as
    two: which way the surface went through that position is not knowable from the mesh, and
    a shell with a plausible join beats an opening nobody asked for.
    """
    rims, path, where, seen = [], [start], start, {start: 0}
    while True:
        onward = following.get(where)
        if not onward:
            return rims  # an open end, which bounds nothing
        nxt = onward.pop()
        if nxt == start:
            rims.append(path)
            return rims
        at = seen.get(nxt)
        if at is None:
            seen[nxt] = len(path)
            path.append(nxt)
        else:
            rims.append(path[at:])
            for stale in path[at + 1:]:
                del seen[stale]
            path = path[:at] + [nxt]
        where = nxt


def _span(points: torch.Tensor) -> float:
    """How far apart the two furthest of ``points`` are, read off the box they sit in: the
    same yardstick ``floaters`` measures a piece by, and cheap enough to take once for a
    whole surface and once per rim."""
    if points.shape[0] < 2:
        return 0.0
    return float((points.amax(dim=0) - points.amin(dim=0)).norm())


def _bridge(mesh: Mesh, rim: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Triangles across one rim, wound against the surface they close: the rim is flattened
    onto its own plane and ear-clipped, so a concave opening gets its shape rather than a
    disc.

    The winding needs no geometry to decide it. A face walks its boundary in one direction
    and its neighbour walks the shared edge back, so a bridge that runs a rim the way the
    surface ran it is wound the wrong way round, and one that runs it back is right.
    """
    points = mesh.vertices[list(rim)].double()
    centre = points.mean(dim=0)
    basis = torch.linalg.svd(points - centre, full_matrices=False)[2][:2]
    flat = [tuple(row) for row in ((points - centre) @ basis.t()).tolist()]
    order = list(range(len(rim)))
    with_surface = _area(flat, order) >= 0.0
    if not with_surface:
        order.reverse()
    # the rim is flattened by a least-squares fit, so a straight position is straight only to
    # within that fit: the clip decides in units of the squared span it was fitted over
    span = max(max(row[0] for row in flat) - min(row[0] for row in flat),
               max(row[1] for row in flat) - min(row[1] for row in flat))
    ears = _ear_clip(flat, order, 1e-9 * span * span)
    winding = (2, 1, 0) if with_surface else (0, 1, 2)
    return [tuple(rim[ear[at]] for at in winding) for ear in ears or []]


def _area(flat: List[List[float]], order: Sequence[int]) -> float:
    """Twice the signed area of the rim's polygon, which says which way it runs."""
    total = 0.0
    for at, one in enumerate(order):
        two = order[(at + 1) % len(order)]
        total += flat[one][0] * flat[two][1] - flat[two][0] * flat[one][1]
    return total / 2.0


def _ear_clip(flat: List[List[float]], order: List[int],
              tol: float) -> Optional[List[Tuple[int, int, int]]]:
    """The polygon as triangles, or ``None`` when it self-crosses and refuses to be one.

    An ear is a corner whose triangle holds no other rim position and turns the way the
    polygon does; clipping one shortens the polygon by a position, and every simple one has
    at least two of them. A rim walked over a voxel grid runs straight through a quarter of
    its own positions: a straight one is no ear, since the triangle at it would have no area
    to keep and a face with no area is the first thing a writer throws away, so it waits and
    is covered by the ears clipped around it instead.
    """
    left, ears = list(order), []
    while len(left) > 3:
        for at in range(len(left)):
            a, b, c = left[at - 1], left[at], left[(at + 1) % len(left)]
            if _turn(flat, a, b, c) <= tol:
                continue
            if any(_inside(flat, flat[p], a, b, c, tol) for p in left if p not in (a, b, c)):
                continue
            ears.append((a, b, c))
            left.pop(at)
            break
        else:
            return None  # no ear anywhere: the polygon crosses itself, or never enclosed one
    return ears + [tuple(left)] if len(left) == 3 else None


def _turn(flat: List[List[float]], a: int, b: int, c: int) -> float:
    """Which way the rim turns at ``b``, in the plane it was flattened onto."""
    return _cross(flat[b][0] - flat[a][0], flat[b][1] - flat[a][1],
                  flat[c][0] - flat[b][0], flat[c][1] - flat[b][1])


def _inside(flat: List[List[float]], point: List[float], a: int, b: int, c: int,
            tol: float) -> bool:
    """A rim position the ear may not cover: within it, or on the diagonal being cut.

    The diagonal matters as much as the interior. A position on it leaves the polygon in two
    pieces sharing a point, and the clip has no way to notice it stopped clipping one
    polygon.
    """
    corners = (flat[a], flat[b], flat[c])
    sides = []
    for i in range(3):
        one, two = corners[i], corners[(i + 1) % 3]
        sides.append(_cross(two[0] - one[0], two[1] - one[1],
                            point[0] - one[0], point[1] - one[1]))
    if all(one > tol for one in sides):
        return True
    diagonal = (flat[c][0] - flat[a][0], flat[c][1] - flat[a][1])
    if abs(_cross(diagonal[0], diagonal[1], point[0] - flat[a][0],
                  point[1] - flat[a][1])) > tol:
        return False
    along = ((point[0] - flat[a][0]) * diagonal[0] + (point[1] - flat[a][1]) * diagonal[1])
    return 0.0 < along < diagonal[0] ** 2 + diagonal[1] ** 2


def _cross(one_x: float, one_y: float, other_x: float, other_y: float) -> float:
    return one_x * other_y - one_y * other_x


__all__ = ["fill_holes", "open_rims"]
