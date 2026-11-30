"""Casting a stage's image features onto the voxels that condition on them."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

GRID_ROTATION = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

FRONT_VIEW = torch.tensor([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 0.0, -1.0, -2.0],
                           [0.0, 1.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0, 1.0]])

SENSOR_WIDTH = 32.0
SENSOR_HALF = 16.0

PADDING = "border"

FOV_DEGREES = 49.13


@dataclass(frozen=True)
class Camera:
    """Where the camera is and how wide it sees, per batch entry."""

    transform: torch.Tensor
    field_of_view: torch.Tensor

    @property
    def views(self) -> int:
        return self.transform.shape[0]


def front_view(distance: float, views: int = 1,
               field_of_view: Optional[float] = None) -> Camera:
    """A camera straight in front, pulled `distance` away from the unit box."""
    transform = FRONT_VIEW.unsqueeze(0).expand(views, -1, -1).clone()
    transform[:, 1, 3] = -float(distance)
    if field_of_view is None:
        field_of_view = 2.0 * math.atan(0.5 / float(distance))
    return Camera(transform=transform,
                  field_of_view=torch.full((views,), float(field_of_view), dtype=torch.float32))


def camera(fov_degrees: float = FOV_DEGREES, views: int = 1) -> Camera:
    """The camera a picture was taken with: `distance = 0.5 / tan(fov / 2)` on the unit box."""
    radians = math.radians(fov_degrees)
    return front_view(0.5 / math.tan(radians / 2.0), views=views, field_of_view=radians)


def focal_pixels(field_of_view: torch.Tensor, resolution: int) -> torch.Tensor:
    """The lens in pixels, from the sensor it is quoted against."""
    focal = SENSOR_HALF / torch.tan(field_of_view.to(torch.float32) / 2.0)
    return focal * resolution / SENSOR_WIDTH


def voxel_world(coords: torch.Tensor, resolution: int, mesh_scale: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Voxel indices in the camera's frame, centred, turned, divided by the object's scale."""
    if resolution < 1:
        raise ValueError(f"a grid of {resolution} holds no voxel")
    batch = coords[:, 0].long()
    if resolution == 1:
        normalised = coords[:, 1:].to(torch.float32) * 0.0
    else:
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


def at_home(camera: Camera, like: torch.Tensor) -> Camera:
    """The camera's numbers where ``like`` lives.

    A camera describes the shot a picture was taken from, which is no device\'s property:
    built from floats on the CPU, it has to follow the positions it is read against.
    """
    return Camera(camera.transform.to(like), camera.field_of_view.to(like))


def project_to_pixels(world: torch.Tensor, camera: Camera, resolution: int
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positions to pixels, with the grid centre landing on the pixel centre."""
    camera = at_home(camera, world)
    batch, tokens = world.shape[0], world.shape[-2]
    ones = torch.ones((*world.shape[:-1], 1), device=world.device, dtype=world.dtype)
    homogeneous = torch.cat([world, ones], dim=-1)
    inverse = torch.linalg.inv(camera.transform.to(torch.float32)).to(camera.transform.dtype)
    camera_point = torch.matmul(homogeneous, inverse.transpose(-2, -1))[..., :3]
    x, y, z = camera_point.unbind(dim=-1)
    focal = focal_pixels(camera.field_of_view, resolution).to(world).unsqueeze(-1)
    depth = -z
    x_pixel = focal * x / (depth + 1e-8) + resolution / 2.0
    y_pixel = -focal * y / (depth + 1e-8) + resolution / 2.0
    inside = ((x_pixel >= 0) & (x_pixel < resolution)
              & (y_pixel >= 0) & (y_pixel < resolution) & (depth > 0))
    return torch.stack([x_pixel, y_pixel], dim=-1), depth, inside


def sample(feature_map: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Read a feature map at pixels counted from its top-left corner."""
    resolution = feature_map.shape[-1]
    normalised = (pixels + 0.5) / resolution * 2.0 - 1.0
    grid = normalised.view(feature_map.shape[0], -1, 1, 2).to(feature_map.dtype)
    sampled = F.grid_sample(feature_map, grid, mode="bilinear", padding_mode=PADDING,
                            align_corners=False)
    return sampled.squeeze(-1).transpose(1, 2)


def cast(feature_map: torch.Tensor, world: torch.Tensor, camera: Camera, resolution: int,
         batch: Optional[torch.Tensor] = None) -> torch.Tensor:
    """A map read at each position: `[N, C]` for sparse rows, `[B, N, C]` for a dense grid."""
    if world.dim() == 3:
        return sample(feature_map, project_to_pixels(world, camera, resolution)[0])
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
                       project_to_pixels(world[rows].unsqueeze(0), single, resolution)[0])
        out[rows] = found.squeeze(0)
    return out


@dataclass(frozen=True)
class StageMaps:
    """The patch grid, its upsample when there is one, and the resolution both were read at."""

    patches: torch.Tensor
    upsampled: Optional[torch.Tensor]
    image_resolution: int

    @property
    def channels(self) -> int:
        return self.patches.shape[1] + (0 if self.upsampled is None else self.upsampled.shape[1])


def condition_on(stage: StageMaps, world: torch.Tensor, camera: Camera,
                 batch: Optional[torch.Tensor] = None, views: int = 1) -> torch.Tensor:
    """Every view sampled and averaged, in fp32 so a bf16 map cannot lose the mean."""
    total = None
    for view in range(views):
        picked = slice(view, None, views)
        cast_maps = stage.patches[picked], stage.upsampled
        answer = cast(cast_maps[0], world,
                      Camera(camera.transform[picked], camera.field_of_view[picked]),
                      stage.image_resolution, batch)
        if cast_maps[1] is not None:
            answer = torch.cat([answer, cast(cast_maps[1], world,
                                             Camera(camera.transform[picked],
                                                    camera.field_of_view[picked]),
                                             stage.image_resolution, batch)], dim=-1)
        total = answer.float() if total is None else total.add_(answer.float())
    return (total / views).to(answer.dtype)
