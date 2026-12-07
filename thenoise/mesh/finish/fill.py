from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from ..extract import Mesh, counts, edge_keys, edge_pairs, how_many

logger = logging.getLogger(__name__)

#: A rim needs three positions to bound anything.
MINIMUM_RIM = 3

ARTEFACT_EDGES = 8.0


@dataclass(frozen=True)
class Openings:
    """The rims a surface leaves open, and the two things about that surface every later
    question is measured against: the census of its wound edges, and the length they average."""

    rims: List[List[int]]
    census: Tuple[Tensor, Tensor]
    mean_edge: float


def close_artefacts(mesh: Mesh) -> Mesh:
    """``mesh`` with the openings the cut left bridged, and nothing else decided about it."""
    opened = open_rims(mesh)
    if not opened.rims:
        return mesh
    count = mesh.vertices.shape[0]
    limit = ARTEFACT_EDGES * opened.mean_edge
    added: List[Sequence[int]] = []
    closed = 0
    for rim in opened.rims:
        if _span(mesh.vertices[list(rim)]) > limit:
            continue
        bridge = _bridge(mesh, rim)
        if not bridge or bool(_running_with(opened.census,
                                            mesh.faces.new_tensor(bridge), count).any()):
            continue
        added.extend(bridge)
        closed += 1
    if not added:
        return mesh
    logger.info("holes: bridged %d openings the cut left with %d triangles", closed, len(added))
    return Mesh(mesh.vertices,
                torch.cat([mesh.faces, mesh.faces.new_tensor(added)]), mesh.colors)


def open_rims(mesh: Mesh) -> Openings:
    """Each opening as its rim, walked over the faces a reader is given — directions counted
    apart, because an edge run three times reads as interior and would tear a rim in two."""
    count = mesh.vertices.shape[0]
    drawn = mesh.faces[mesh.drawable_faces()]
    census = counts(edge_keys(edge_pairs(drawn), count, wound=True))
    values, times = census
    left = times - how_many(census, values % count * count + values // count)
    mean = _mean_edge(drawn, mesh.vertices)
    if not bool((left > 0).any()):
        return Openings([], census, mean)
    ends = torch.stack([values // count, values % count], dim=1)[left > 0]
    ends = ends.repeat_interleave(left[left > 0], dim=0)

    following: Dict[int, List[int]] = {}
    for one, two in ends.tolist():
        following.setdefault(one, []).append(two)

    rims: List[List[int]] = []
    for start in list(following):
        while following.get(start):
            rims.extend(_walk(start, following))
    return Openings([one for one in rims if len(one) >= MINIMUM_RIM], census, mean)


def _walk(start: int, following: Dict[int, List[int]]) -> List[List[int]]:
    """The closed walks out of ``start``, consuming the rim edges as it goes. Coming back onto
    a position already on the path closes a loop there, so a pinch caps as two openings."""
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


def _mean_edge(faces: Tensor, points: Tensor) -> float:
    """How far apart the cut's own positions are, which is the only scale an artefact has."""
    pairs = edge_pairs(faces)
    return float((points[pairs[:, 0]] - points[pairs[:, 1]]).norm(dim=1).mean())


def _span(points: Tensor) -> float:
    """Corner to corner of the box ``points`` sit in."""
    if points.shape[0] < 2:
        return 0.0
    return float((points.amax(dim=0) - points.amin(dim=0)).norm())


def _running_with(census: Tuple[Tensor, Tensor], caps: Tensor, count: int) -> Tensor:
    """Which of ``caps`` run an edge more than once between them and the surface: such a cap is
    wound inside out, so its whole opening is left rather than half filled."""
    key = edge_keys(edge_pairs(caps), count, wound=True)
    one, own = counts(key)
    twice = own + how_many(census, one)
    return torch.isin(key.reshape(caps.shape[0], 3), one[twice > 1]).any(dim=1)


def _bridge(mesh: Mesh, rim: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Triangles across one rim, ear-clipped in the rim's own plane so a concave opening keeps
    its shape rather than getting a disc, wound against the neighbour walking the edge back."""
    points = mesh.vertices[list(rim)].double()
    centre = points.mean(dim=0)
    basis = torch.linalg.svd(points - centre, full_matrices=False)[2][:2]
    flat = [tuple(row) for row in ((points - centre) @ basis.t()).tolist()]
    order = list(range(len(rim)))
    with_surface = _area(flat, order) >= 0.0
    if not with_surface:
        order.reverse()
    # the clip decides in areas, so its tolerance is the square of the span it works in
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
    """The polygon as triangles, or ``None`` when it crosses itself. A rim walked over a voxel
    grid has straight corners, which enclose nothing and wait to be covered by their ears."""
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
    """A rim position the ear may not cover: inside it, or on the diagonal being cut, which
    would split the polygon into two pieces that share only a point."""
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


__all__ = ["ARTEFACT_EDGES", "Openings", "close_artefacts", "open_rims"]
