from __future__ import annotations
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from ..extract import Mesh

TETRAHEDRON = 4


def reduce_to(mesh: Mesh, keep: float) -> Mesh:
    """``mesh`` with ``keep`` of its triangles."""
    cut = mesh.faces.shape[0]
    
    if keep >= 1.0 or cut <= TETRAHEDRON:
        return mesh

    import fast_simplification

    local = mesh.cpu()
    points = local.vertices.to(torch.float64).numpy()
    triangles = local.faces.to(torch.int32).numpy()
    *_, collapsed = fast_simplification.simplify(
        points, triangles,
        target_count=min(cut - 1, max(TETRAHEDRON, round(cut * keep))),
        return_collapses=True)
    
    points, faces, landing = fast_simplification.replay_simplification(points, triangles,
                                                                        collapsed)
    return Mesh(
        torch.as_tensor(points, dtype=mesh.vertices.dtype, device=mesh.vertices.device),
        torch.as_tensor(np.asarray(faces, dtype=np.int64), dtype=mesh.faces.dtype,
                        device=mesh.faces.device),
        _survivors(mesh.colors, collapsed, landing, len(points)),
    )


def _survivors(colours: Optional[Tensor], collapsed, landing, rows: int) -> Optional[Tensor]:
    """One colour per vertex the reducer left standing: a vertex folded into another leaves
    its colour behind on the one that stayed."""
    if colours is None:
        return None

    device = colours.device
    onto = torch.as_tensor(landing, device=device)
    folded = torch.as_tensor(collapsed[:, 1], device=device)
    left = torch.ones(colours.shape[0], dtype=torch.bool, device=device)
    left[folded] = False
    kept = colours.new_zeros((rows, colours.shape[1]))
    kept.scatter_(0, onto[left, None], colours[left])
    return kept


__all__ = ["reduce_to"]
