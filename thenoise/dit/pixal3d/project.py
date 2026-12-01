"""Casting a stage's image features onto the voxels that condition on them."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

GRID_ROTATION = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

FOV_DEGREES = 49.13

PADDING = "border"


@dataclass(frozen=True)
class Camera:
    """Where the camera is and how wide it sees, per view."""

    transform: torch.Tensor
    field_of_view: torch.Tensor

    @property
    def views(self) -> int:
        return self.transform.shape[0]


def camera(fov_degrees: float = FOV_DEGREES, views: int = 1) -> Camera:
    """A camera straight in front of the unit box, back far enough to see it through ``fov``."""
    radians = math.radians(fov_degrees)
    transform = torch.tensor([[1.0, 0.0, 0.0, 0.0],
                              [0.0, 0.0, -1.0, -0.5 / math.tan(radians / 2.0)],
                              [0.0, 1.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    return Camera(transform=transform.unsqueeze(0).expand(views, -1, -1).contiguous(),
                  field_of_view=torch.full((views,), radians, dtype=torch.float32))


def focal_pixels(field_of_view: torch.Tensor, resolution: int) -> torch.Tensor:
    """The lens in pixels of a frame `resolution` wide."""
    return resolution / (2.0 * torch.tan(field_of_view.to(torch.float32) / 2.0))


def voxel_world(coords: torch.Tensor, resolution: int, mesh_scale: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Voxel indices in the camera's frame, centred, turned, divided by the object's scale."""
    batch = coords[:, 0].long()
    normalised = coords[:, 1:].to(torch.float32) / (resolution - 1) * 2.0 - 1.0
    turned = normalised @ GRID_ROTATION.to(coords.device, torch.float32).T
    scale = mesh_scale.reshape(-1).to(coords.device, torch.float32)[batch % mesh_scale.numel()]
    return turned / scale.unsqueeze(-1) / 2.0, batch


def dense_world(resolution: int, mesh_scale: torch.Tensor, batch: int, device,
                dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Every cell of a dense grid, which is how the structure stage conditions."""
    axis = torch.linspace(-1.0, 1.0, resolution, device=device, dtype=dtype)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    grid = grid @ GRID_ROTATION.to(device, dtype).T
    scale = mesh_scale.to(device, dtype)
    scale = scale.expand(batch) if scale.ndim == 0 else scale
    return grid.unsqueeze(0).expand(batch, -1, -1).clone() / scale.view(-1, 1, 1) / 2.0


def project_to_pixels(world: torch.Tensor, camera: Camera, resolution: int
                      ) -> torch.Tensor:
    """Positions to pixels counted in a frame `resolution` wide, the grid centre landing on
    the pixel centre."""
    transform = camera.transform.to(world)
    ones = torch.ones((*world.shape[:-1], 1), device=world.device, dtype=world.dtype)
    homogeneous = torch.cat([world, ones], dim=-1)
    inverse = torch.linalg.inv(transform.to(torch.float32)).to(world.dtype)
    camera_point = torch.matmul(homogeneous, inverse.transpose(-2, -1))[..., :3]
    x, y, z = camera_point.unbind(dim=-1)
    focal = focal_pixels(camera.field_of_view, resolution).to(world).unsqueeze(-1)
    depth = (-z).clamp(min=1e-8)
    x_pixel = focal * x / depth + resolution / 2.0
    y_pixel = -focal * y / depth + resolution / 2.0
    return torch.stack([x_pixel, y_pixel], dim=-1)


def sample(feature_map: torch.Tensor, pixels: torch.Tensor, resolution: int) -> torch.Tensor:
    """Read a map at pixels counted in a frame `resolution` wide, not the map's own edge."""
    normalised = (pixels + 0.5) / resolution * 2.0 - 1.0
    grid = normalised.view(feature_map.shape[0], -1, 1, 2).to(feature_map.dtype)
    sampled = F.grid_sample(feature_map, grid, mode="bilinear", padding_mode=PADDING,
                            align_corners=False)
    return sampled.squeeze(-1).transpose(1, 2)


def cast(feature_map: torch.Tensor, world: torch.Tensor, camera: Camera, resolution: int,
         batch: Optional[torch.Tensor] = None) -> torch.Tensor:
    """A map read at each position: `[N, C]` for sparse rows, `[B, N, C]` for a dense grid."""
    if world.dim() == 3:
        return sample(feature_map, project_to_pixels(world, camera, resolution), resolution)
    if batch is None:
        raise ValueError("sparse positions need to say which batch entry each one belongs to")
    out = torch.zeros((world.shape[0], feature_map.shape[1]), device=feature_map.device,
                      dtype=feature_map.dtype)
    for entry in range(int(batch.max().item()) + 1):
        rows = batch == entry
        if not bool(rows.any()):
            continue
        view = entry % camera.views
        single = Camera(camera.transform[view:view + 1], camera.field_of_view[view:view + 1])
        found = sample(feature_map[view:view + 1],
                       project_to_pixels(world[rows].unsqueeze(0), single, resolution),
                       resolution)
        out[rows] = found.squeeze(0)
    return out


@dataclass(frozen=True)
class StageMaps:
    """The patch grid, its upsample when there is one, and the resolution both were read at."""

    patches: torch.Tensor
    upsampled: Optional[torch.Tensor]
    image_resolution: int


def condition_on(stage: StageMaps, world: torch.Tensor, camera: Camera,
                 batch: Optional[torch.Tensor] = None, views: int = 1) -> torch.Tensor:
    """Every view sampled and averaged, in fp32 so a bf16 map cannot lose the mean. Both maps
    are laid out per view, as the conditioner fills them."""
    total = None
    for view in range(views):
        picked = slice(view, None, views)
        lens = Camera(camera.transform[picked], camera.field_of_view[picked])
        halves = [stage.patches[picked]]
        if stage.upsampled is not None:
            halves.append(stage.upsampled[picked])
        read = [cast(one, world, lens, stage.image_resolution, batch) for one in halves]
        answer = read[0] if len(read) == 1 else torch.cat(read, dim=-1)
        total = answer.float() if total is None else total.add_(answer.float())
    return (total / views).to(answer.dtype)


__all__ = ["Camera", "FOV_DEGREES", "GRID_ROTATION", "PADDING", "StageMaps", "camera",
           "cast", "condition_on", "dense_world", "focal_pixels", "project_to_pixels",
           "sample", "voxel_world"]
