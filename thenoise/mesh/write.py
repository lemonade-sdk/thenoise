"""Mesh writers: OBJ, binary glTF, STL, with no third-party dependency."""
from __future__ import annotations

import json
import logging
import struct
from pathlib import Path

import numpy as np
import torch

from .extract import Mesh

GLB_MAGIC = 0x46546C67
_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963
_COMPONENT = {torch.uint8: (5121, True), torch.int32: (5125, False),
              torch.float32: (5126, False)}
_ALIGNMENT = 4

logger = logging.getLogger(__name__)

_SPAN = 1 << 20


def _spans(count: int):
    for low in range(0, count, _SPAN):
        yield low, min(low + _SPAN, count)


def _byte_length(values: torch.Tensor) -> int:
    return values.numel() * values.element_size()


def _padding(offset: int) -> int:
    """The bytes from an offset to the next aligned line, which every block needs."""
    return -offset % _ALIGNMENT


def _host(mesh: Mesh) -> Mesh:
    """Every writer starts here: on the host, finite, and without the faces no reader can draw."""
    if mesh.is_empty:
        raise ValueError("there is no mesh to write")
    if not bool(torch.isfinite(mesh.vertices).all()):
        raise ValueError("the sampled field left a position that is not a number")
    local, held = mesh.cpu().for_a_reader()
    if local.is_empty:
        raise ValueError("every triangle was faceless: there is no surface to write")
    left_out = mesh.faces.shape[0] - local.faces.shape[0]
    if left_out or held:
        logger.info("write: %d of %d triangles have no shape to draw and were left out; %d "
                    "thin ones stayed to hold an edge nothing else spans",
                    left_out, mesh.faces.shape[0], held)
    return local


def _colour_left_out(mesh: Mesh, container: str) -> None:
    if mesh.colors is not None:
        logger.info("write: %s carries no vertex colour, so the paint on %d positions is "
                    "left out", container, mesh.colors.shape[0])


def write_obj(mesh: Mesh, path: str | Path) -> Mesh:
    """``v`` and ``vn`` lines then ``f v//vn`` lines, 1-based as OBJ counts."""
    local = _host(mesh)
    _colour_left_out(mesh, "obj")
    normals = local.smooth_normals()
    corners = (local.faces + 1).tolist()
    with open(path, "w", encoding="utf-8") as text:
        for low, high in _spans(local.vertices.shape[0]):
            text.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n"
                               for x, y, z in local.vertices[low:high].tolist()))
        for low, high in _spans(normals.shape[0]):
            text.write("".join(f"vn {x:.6f} {y:.6f} {z:.6f}\n"
                               for x, y, z in normals[low:high].tolist()))
        for low, high in _spans(len(corners)):
            text.write("".join(f"f {a}//{a} {b}//{b} {c}//{c}\n"
                               for a, b, c in corners[low:high]))
    return local


def write_glb(mesh: Mesh, path: str | Path) -> Mesh:
    """One primitive under a diffuse material: a metal default renders vertex colour black."""
    local = _host(mesh)
    # A colour keeps a byte per channel: a reader mixes between vertices, not within one.
    attributes = {"POSITION": local.vertices.to(torch.float32).contiguous(),
                  "NORMAL": local.smooth_normals().to(torch.float32).contiguous()}
    if local.colors is not None:
        attributes["COLOR_0"] = ((local.colors.clamp(0.0, 1.0) * 255.0).round()
                                 .to(torch.uint8).contiguous())
    indices = local.faces.to(torch.int32).contiguous().reshape(-1)
    # The body is written in this order, so the header's offsets cannot drift from the bytes.
    blocks = [(name, values, _ARRAY_BUFFER) for name, values in attributes.items()]
    blocks.append(("INDICES", indices, _ELEMENT_ARRAY_BUFFER))

    views, accessors, reached = [], [], 0
    for place, (name, values, target) in enumerate(blocks):
        reached += _padding(reached)
        code, normalized = _COMPONENT[values.dtype]
        views.append({"buffer": 0, "byteOffset": reached, "byteLength": _byte_length(values),
                      "target": target})
        accessor = {"bufferView": place, "componentType": code, "count": values.shape[0],
                    "type": "SCALAR" if values.ndim == 1
                    else ("VEC3" if values.shape[1] == 3 else "VEC4")}
        if normalized:
            accessor["normalized"] = True
        elif name == "POSITION":
            accessor["min"] = values.amin(dim=0).tolist()
            accessor["max"] = values.amax(dim=0).tolist()
        accessors.append(accessor)
        reached += views[-1]["byteLength"]
    body = reached

    document = {
        "asset": {"version": "2.0", "generator": "thenoise"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {name: place
                                                   for place, name in enumerate(attributes)},
                                    "material": 0,
                                    "indices": len(accessors) - 1}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                "metallicFactor": 0.0,
                                                "roughnessFactor": 1.0}}],
        "buffers": [{"byteLength": body}],
        "bufferViews": views,
        "accessors": accessors,
    }
    head = json.dumps(document, separators=(",", ":")).encode("utf-8")
    # Every length the header carries is known from the mesh, so the body streams after it.
    head_pad, body_pad = _padding(len(head)), _padding(body)
    with open(path, "wb") as out:
        out.write(struct.pack("<III", GLB_MAGIC, 2,
                              12 + 8 + len(head) + head_pad + 8 + body + body_pad))
        out.write(struct.pack("<II", len(head) + head_pad, 0x4E4F534A) + head
                  + b" " * head_pad)
        out.write(struct.pack("<II", body + body_pad, 0x004E4942))
        written = 0
        for view, (_, values, _) in zip(views, blocks):
            out.write(b"\0" * (view["byteOffset"] - written))
            for low, high in _spans(values.shape[0]):
                out.write(values[low:high].numpy().tobytes())
            written = view["byteOffset"] + view["byteLength"]
        out.write(b"\0" * body_pad)
    return local


_STL_DTYPE = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", 9), ("attributes", "<u2")])


def write_stl(mesh: Mesh, path: str | Path) -> Mesh:
    """Binary STL: independent triangles with their own normals, which is what a cut is.
    Units are whatever the model's space means to whoever opens it."""
    local = _host(mesh)
    _colour_left_out(mesh, "stl")
    faces = local.faces.shape[0]
    positions = local.vertices.to(torch.float32)
    with open(path, "wb") as out:
        out.write(b"thenoise".ljust(80, b"\0") + struct.pack("<I", faces))
        for low, high in _spans(faces):
            corners = positions[local.faces[low:high]]
            # Rebuilt per chunk rather than taken off the mesh: no whole-mesh temporary here.
            cross = torch.linalg.cross(corners[:, 1] - corners[:, 0],
                                       corners[:, 2] - corners[:, 0])
            records = np.empty(corners.shape[0], dtype=_STL_DTYPE)
            records["attributes"] = 0
            records["normal"] = (cross / cross.norm(dim=-1, keepdim=True)
                                 .clamp(min=1e-12)).numpy()
            records["vertices"] = corners.reshape(-1, 9).numpy()
            records.tofile(out)
    return local


def write_mesh(mesh: Mesh, path: str | Path,
               output_format: str | None = None) -> Mesh:
    """The mesh in ``output_format``, or in the format ``path``'s extension promises."""
    if output_format is None:
        output_format = Path(path).suffix[1:].lower()
    if output_format == "glb":
        return write_glb(mesh, path)
    if output_format == "obj":
        return write_obj(mesh, path)
    if output_format == "stl":
        return write_stl(mesh, path)
    raise ValueError(f"no mesh writer for {output_format!r}")


__all__ = ["write_glb", "write_mesh", "write_obj", "write_stl"]
