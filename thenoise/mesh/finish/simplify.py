from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ..extract import Mesh

# A tetrahedron is the least a closed shape can have.
TETRAHEDRON = 4


def reduce_to(mesh: Mesh, keep: float) -> Mesh:
    """``mesh`` with ``keep`` of its triangles."""
    cut = mesh.faces.shape[0]
    # Nothing can come off a tetrahedron without opening it, and the reducer refuses a
    # target at or above the count it is given -- which rounding a fraction does.
    if keep >= 1.0 or cut <= TETRAHEDRON:
        return mesh

    import fast_simplification

    local = mesh.cpu()
    source = local.vertices.to(torch.float64).numpy()
    facets = local.faces.to(torch.int32).numpy()
    points, faces, collapses = fast_simplification.simplify(
        source, facets,
        target_count=min(cut - 1, max(TETRAHEDRON, round(cut * keep))),
        return_collapses=True,
    )
    # The reducer answers with positions alone; the replay says where each source point
    # folded to, which is the only thing a colour can follow.
    _, _, landed = fast_simplification.replay_simplification(source, facets, collapses)
    points = torch.as_tensor(points, dtype=mesh.vertices.dtype,
                             device=mesh.vertices.device)
    faces = torch.as_tensor(np.asarray(faces, dtype=np.int64), dtype=mesh.faces.dtype,
                            device=mesh.faces.device)
    return Mesh(points, faces, _repainted(mesh, points.shape[0], landed))


def _repainted(mesh: Mesh, kept: int, landed) -> Tensor | None:
    """Each point the reducer made, wearing the average colour of the source points that
    folded into it."""
    if mesh.colors is None:
        return None
    where = torch.as_tensor(landed, dtype=torch.long, device=mesh.colors.device)
    worn = torch.zeros((kept, 3), dtype=torch.float32, device=mesh.colors.device)
    worn.index_add_(0, where, mesh.colors.to(torch.float32))
    crowd = torch.bincount(where, minlength=kept).unsqueeze(-1)
    return (worn / crowd.clamp(min=1)).to(mesh.colors.dtype)


__all__ = ["reduce_to"]
