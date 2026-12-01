from __future__ import annotations
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from ..extract import Mesh

TETRAHEDRON = 4


def reduce_to(mesh: Mesh, budget: int) -> Mesh:
    """``mesh`` within ``budget`` triangles; 0 is no budget, and a mesh already under one
    is handed back rather than touched."""
    cut = mesh.faces.shape[0]

    if budget <= 0 or budget >= cut or cut <= TETRAHEDRON:
        return mesh

    import fast_simplification

    local = mesh.cpu()
    points = local.vertices.to(torch.float64).numpy()
    triangles = local.faces.to(torch.int32).numpy()
    *_, collapsed = fast_simplification.simplify(
        points, triangles, target_count=max(TETRAHEDRON, budget),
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
    """One colour per vertex the reducer left standing, from the vertex it folded it into.

    Gathered on the host beside the positions the reducer already moved: scattering the
    landing map on the device was no faster and faults on gfx1151.
    """
    if colours is None:
        return None

    host = colours.detach().cpu().numpy()
    left = np.ones(host.shape[0], dtype=bool)
    left[collapsed[:, 1]] = False
    kept = np.zeros((rows, host.shape[1]), dtype=host.dtype)
    kept[landing[left]] = host[left]
    return torch.from_numpy(kept).to(device=colours.device, dtype=colours.dtype)


__all__ = ["reduce_to"]
