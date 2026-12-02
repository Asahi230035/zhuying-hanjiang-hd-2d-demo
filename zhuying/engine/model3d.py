"""Standard glTF 2.0 (.glb / .gltf) and Wavefront .obj 3D model pipeline.

Supports a dual-track material architecture for Blender MCP assets:
1. Engine-material track (`extras.zhuying_material`): maps directly into the engine's
   12-float scene mesh format using built-in procedural/craft materials (swaying cloth,
   wet stone, glowing lantern cores, roof tiles, etc.).
2. Embedded PBR texture track (standard glTF 2.0): extracts embedded BaseColor, Normal,
   and Emissive PNG/JPG textures from `.glb` files into GPU-ready 15-float vertex batches
   (`pos3, normal3, uv2, tangent4, color3`) that participate in deferred shading, PCSS
   shadows, 6-slot point shadows, 4-bounce voxel GI, and planar water reflections.
"""
import base64
from dataclasses import dataclass
from functools import lru_cache
import io
import json
from math import cos, pi, sin
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from zhuying.paths import MODELS

_GLTF_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_GLTF_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


@dataclass
class TexturedPrimitive:
    """One glTF primitive carrying embedded PBR textures and 15-float vertices."""

    vertices: np.ndarray  # shape (N, 15): pos3, normal3, uv2, tangent4, color3
    base_color_image: Image.Image | None = None
    normal_image: Image.Image | None = None
    emissive_image: Image.Image | None = None
    base_factor: tuple = (1.0, 1.0, 1.0)
    emissive_factor: tuple = (0.0, 0.0, 0.0)
    roughness: float = 0.85
    allow_cutaway: bool = True
    mean_color: tuple = (0.65, 0.65, 0.65)


@dataclass
class ModelAsset:
    """Complete loaded 3D asset with optional engine-material and PBR-textured geometry."""

    engine_vertices: np.ndarray  # shape (N, 12)
    pbr_primitives: tuple[TexturedPrimitive, ...] = ()

    @property
    def has_geometry(self):
        return len(self.engine_vertices) > 0 or len(self.pbr_primitives) > 0


def _quat_to_mat4(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype="f4")


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype="f4").reshape(4, 4).T
    m = np.eye(4, dtype="f4")
    if "scale" in node:
        sx, sy, sz = node["scale"]
        m = np.diag([sx, sy, sz, 1.0]).astype("f4") @ m
    if "rotation" in node:
        m = _quat_to_mat4(node["rotation"]) @ m
    if "translation" in node:
        tx, ty, tz = node["translation"]
        t = np.eye(4, dtype="f4")
        t[:3, 3] = (tx, ty, tz)
        m = t @ m
    return m


def _read_accessor(gltf, buffers, acc_idx):
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]
    dtype = np.dtype(_GLTF_COMPONENT_DTYPE[acc["componentType"]])
    comps = _GLTF_TYPE_COUNTS[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    item_bytes = dtype.itemsize * comps
    if not stride or stride == item_bytes:
        arr = np.frombuffer(buf, dtype=dtype, count=count * comps, offset=offset)
        arr = arr.reshape(count, comps) if comps > 1 else arr
    else:
        raw = np.frombuffer(buf, dtype=np.uint8, count=count * stride, offset=offset).reshape(count, stride)
        arr = np.ascontiguousarray(raw[:, :item_bytes]).view(dtype)
        arr = arr.reshape(count, comps) if comps > 1 else arr.reshape(count)
    return arr.astype("f4") if dtype == np.float32 else arr


def _compute_normals(positions):
    tris = positions.reshape(-1, 3, 3)
    ab = tris[:, 1] - tris[:, 0]
    ac = tris[:, 2] - tris[:, 0]
    n = np.cross(ab, ac)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(norm, 1e-6)
    return np.repeat(n, 3, axis=0).astype("f4")


def _compute_tangents(positions, uvs):
    """Compute per-triangle Mikk-compatible tangent vectors (tx, ty, tz, handedness)."""
    tris_p = positions.reshape(-1, 3, 3)
    tris_uv = uvs.reshape(-1, 3, 2)
    e1 = tris_p[:, 1] - tris_p[:, 0]
    e2 = tris_p[:, 2] - tris_p[:, 0]
    duv1 = tris_uv[:, 1] - tris_uv[:, 0]
    duv2 = tris_uv[:, 2] - tris_uv[:, 0]
    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    safe = np.where(np.abs(det) > 1e-6, 1.0 / np.where(np.abs(det) > 1e-6, det, 1.0), 0.0)
    t = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * safe[:, None]
    tlen = np.linalg.norm(t, axis=1, keepdims=True)
    fallback = np.array((1.0, 0.0, 0.0), dtype="f4")
    t = np.where(tlen > 1e-5, t / np.maximum(tlen, 1e-5), fallback)
    out = np.ones((len(t), 4), dtype="f4")
    out[:, :3] = t
    return np.repeat(out, 3, axis=0)


def _decode_gltf_image(gltf, buffers, base_dir, tex_info):
    if not tex_info or "index" not in tex_info:
        return None
    tex = gltf.get("textures", [])[tex_info["index"]]
    src_idx = tex.get("source")
    if src_idx is None:
        return None
    img_def = gltf.get("images", [])[src_idx]
    if "bufferView" in img_def:
        bv = gltf["bufferViews"][img_def["bufferView"]]
        buf = buffers[bv["buffer"]]
        off = bv.get("byteOffset", 0)
        raw = buf[off : off + bv["byteLength"]]
        return Image.open(io.BytesIO(raw)).convert("RGBA")
    uri = img_def.get("uri", "")
    if uri.startswith("data:"):
        raw = base64.b64decode(uri.split(",", 1)[1])
        return Image.open(io.BytesIO(raw)).convert("RGBA")
    if uri:
        return Image.open(base_dir / uri).convert("RGBA")
    return None


def load_gltf_asset(path, default_material=19.0, allow_cutaway=True):
    """Load a glTF 2.0 (.glb/.gltf) asset supporting both engine materials and embedded PBR textures."""
    path = Path(path)
    raw = path.read_bytes()
    buffers = []
    if path.suffix.lower() == ".glb":
        magic, version, _length = struct.unpack_from("<4sII", raw, 0)
        if magic != b"glTF" or version != 2:
            raise ValueError(f"Unsupported GLB header in {path}")
        pos = 12
        gltf = None
        bin_chunk = b""
        while pos < len(raw):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
            pos += 8
            chunk_data = raw[pos : pos + chunk_len]
            pos += chunk_len
            if chunk_type == 0x4E4F534A:
                gltf = json.loads(chunk_data.decode("utf-8"))
            elif chunk_type == 0x004E4942:
                bin_chunk = chunk_data
        buffers.append(bin_chunk)
    else:
        gltf = json.loads(raw.decode("utf-8"))
        for b in gltf.get("buffers", []):
            uri = b.get("uri", "")
            if uri.startswith("data:"):
                buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            else:
                buffers.append((path.parent / uri).read_bytes())

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    materials = gltf.get("materials", [])
    engine_chunks = []
    pbr_primitives = []

    def visit_node(node_idx, parent_mat):
        node = nodes[node_idx]
        world_mat = parent_mat @ _node_matrix(node)
        normal_mat = np.linalg.inv(world_mat[:3, :3]).T
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            for prim in mesh.get("primitives", []):
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos_arr = _read_accessor(gltf, buffers, attrs["POSITION"]).astype("f4")
                if "indices" in prim:
                    idx = _read_accessor(gltf, buffers, prim["indices"]).astype(np.int64).ravel()
                else:
                    idx = np.arange(len(pos_arr), dtype=np.int64)

                p_world = (pos_arr @ world_mat[:3, :3].T) + world_mat[:3, 3]
                p_tri = p_world[idx]

                if "NORMAL" in attrs:
                    n_arr = _read_accessor(gltf, buffers, attrs["NORMAL"]).astype("f4")
                    n_world = n_arr @ normal_mat.T
                    n_world /= np.maximum(np.linalg.norm(n_world, axis=1, keepdims=True), 1e-6)
                    n_tri = n_world[idx]
                else:
                    n_tri = _compute_normals(p_tri)

                if "TEXCOORD_0" in attrs:
                    uv_tri = _read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype("f4")[idx]
                else:
                    uv_tri = p_tri[:, (0, 2)] * 0.5

                mat_def = materials[prim["material"]] if "material" in prim and prim["material"] < len(materials) else {}
                pbr = mat_def.get("pbrMetallicRoughness", {})
                extras = mat_def.get("extras", {})

                base_img = _decode_gltf_image(gltf, buffers, path.parent, pbr.get("baseColorTexture"))
                norm_img = _decode_gltf_image(gltf, buffers, path.parent, mat_def.get("normalTexture"))
                emis_img = _decode_gltf_image(gltf, buffers, path.parent, mat_def.get("emissiveTexture"))
                has_embedded = any(im is not None for im in (base_img, norm_img, emis_img))

                base_tint = np.array(pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])[:3], dtype="f4")
                if "COLOR_0" in attrs:
                    c_arr = _read_accessor(gltf, buffers, attrs["COLOR_0"]).astype("f4")
                    if c_arr.max() > 1.5:
                        c_arr = c_arr / 255.0
                    c_tri = c_arr[idx, :3] * base_tint
                else:
                    c_tri = np.broadcast_to(base_tint, (len(p_tri), 3)).copy()

                if has_embedded and "zhuying_material" not in extras:
                    if "TANGENT" in attrs:
                        t_arr = _read_accessor(gltf, buffers, attrs["TANGENT"]).astype("f4")
                        t_w = t_arr[:, :3] @ world_mat[:3, :3].T
                        t_w /= np.maximum(np.linalg.norm(t_w, axis=1, keepdims=True), 1e-6)
                        t_tri = np.column_stack((t_w[idx], t_arr[idx, 3]))
                    else:
                        t_tri = _compute_tangents(p_tri, uv_tri)

                    verts15 = np.empty((len(p_tri), 15), dtype="f4")
                    verts15[:, 0:3] = p_tri
                    verts15[:, 3:6] = n_tri
                    verts15[:, 6:8] = uv_tri
                    verts15[:, 8:12] = t_tri
                    verts15[:, 12:15] = c_tri

                    mean_col = tuple(float(v) for v in base_tint)
                    if base_img is not None:
                        s = np.asarray(base_img.resize((16, 16)), dtype="f4")
                        m = s[:, :, 3] > 128
                        if np.any(m):
                            mean_col = tuple(float(v) for v in (s[:, :, :3][m].mean(axis=0) / 255.0 * base_tint))

                    emis_fac = tuple(float(v) for v in mat_def.get("emissiveFactor", [0.0, 0.0, 0.0])[:3])
                    if emis_img is not None and max(emis_fac) <= 0.0:
                        emis_fac = (1.0, 1.0, 1.0)
                    pbr_primitives.append(TexturedPrimitive(
                        vertices=verts15,
                        base_color_image=base_img,
                        normal_image=norm_img,
                        emissive_image=emis_img,
                        base_factor=tuple(float(v) for v in base_tint),
                        emissive_factor=emis_fac,
                        roughness=float(pbr.get("roughnessFactor", 0.85)),
                        allow_cutaway=bool(extras.get("allow_cutaway", allow_cutaway)),
                        mean_color=mean_col,
                    ))
                else:
                    mat_id = float(extras.get("zhuying_material", default_material))
                    out = np.empty((len(p_tri), 12), dtype="f4")
                    out[:, 0:3] = p_tri
                    out[:, 3:6] = n_tri
                    out[:, 6:8] = uv_tri
                    out[:, 8:11] = c_tri
                    out[:, 11] = mat_id
                    engine_chunks.append(out)
        for child in node.get("children", []):
            visit_node(child, world_mat)

    scene_idx = gltf.get("scene", 0)
    scenes = gltf.get("scenes", [])
    roots = scenes[scene_idx].get("nodes", []) if scenes else list(range(len(nodes)))
    identity = np.eye(4, dtype="f4")
    for r in roots:
        visit_node(r, identity)

    eng = np.concatenate(engine_chunks, axis=0) if engine_chunks else np.zeros((0, 12), dtype="f4")
    return ModelAsset(engine_vertices=eng, pbr_primitives=tuple(pbr_primitives))


def load_gltf(path, default_material=19.0):
    """Load engine-material vertices from a glTF 2.0 (.glb/.gltf) file."""
    return load_gltf_asset(path, default_material=default_material).engine_vertices


def load_obj(path, default_material=19.0, tint=(1.0, 1.0, 1.0)):
    """Load a Wavefront .obj file into an (N, 12) float32 vertex array."""
    positions, normals, uvs = [], [], []
    out_p, out_n, out_uv = [], [], []
    for raw_line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vn" and len(parts) >= 4:
            normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vt" and len(parts) >= 3:
            uvs.append((float(parts[1]), float(parts[2])))
        elif tag == "f" and len(parts) >= 4:
            face = []
            for tok in parts[1:]:
                vals = tok.split("/")
                vi = int(vals[0]) - 1
                ti = int(vals[1]) - 1 if len(vals) > 1 and vals[1] else -1
                ni = int(vals[2]) - 1 if len(vals) > 2 and vals[2] else -1
                face.append((vi, ti, ni))
            for k in range(1, len(face) - 1):
                for vi, ti, ni in (face[0], face[k], face[k + 1]):
                    out_p.append(positions[vi])
                    out_uv.append(uvs[ti] if 0 <= ti < len(uvs) else (0.0, 0.0))
                    out_n.append(normals[ni] if 0 <= ni < len(normals) else None)
    if not out_p:
        return np.zeros((0, 12), dtype="f4")
    p_arr = np.asarray(out_p, dtype="f4")
    uv_arr = np.asarray(out_uv, dtype="f4")
    n_arr = _compute_normals(p_arr) if any(n is None for n in out_n) else np.asarray(out_n, dtype="f4")
    out = np.empty((len(p_arr), 12), dtype="f4")
    out[:, 0:3] = p_arr
    out[:, 3:6] = n_arr
    out[:, 6:8] = uv_arr
    out[:, 8:11] = tint
    out[:, 11] = float(default_material)
    return out


def _resolve_model_path(name):
    path = Path(name)
    if path.is_absolute():
        return path if path.exists() else None
    for ext in ("", ".glb", ".gltf", ".obj"):
        candidate = MODELS / f"{name}{ext}"
        if candidate.exists():
            return candidate
    return None


@lru_cache(maxsize=64)
def load_asset(name, default_material=19.0, allow_cutaway=True):
    """Load a cached dual-track ModelAsset from zhuying/assets/models/<name>.(glb|gltf|obj)."""
    path = _resolve_model_path(name)
    if path is None:
        return None
    if path.suffix.lower() in (".glb", ".gltf"):
        return load_gltf_asset(path, default_material=default_material, allow_cutaway=allow_cutaway)
    if path.suffix.lower() == ".obj":
        return ModelAsset(engine_vertices=load_obj(path, default_material=default_material))
    return None


@lru_cache(maxsize=64)
def load_model(name, default_material=19.0):
    """Load cached engine-material (N, 12) vertices from a model file."""
    asset = load_asset(name, default_material=default_material)
    if asset is None or len(asset.engine_vertices) == 0:
        return None
    return asset.engine_vertices


def place_model(mesh_data, x, y, z, scale=1.0, yaw=0.0):
    """Transform an (N, 12) engine-material vertex array into world coordinates."""
    if mesh_data is None or len(mesh_data) == 0:
        return np.zeros((0, 12), dtype="f4")
    out = mesh_data.copy()
    out[:, :3] *= float(scale)
    if yaw:
        cs, sn = cos(yaw), sin(yaw)
        for col in (0, 3):
            ox = out[:, col].copy()
            oz = out[:, col + 2].copy()
            out[:, col] = ox * cs - oz * sn
            out[:, col + 2] = ox * sn + oz * cs
    out[:, :3] += (float(x), float(y), float(z))
    return out


def place_pbr_primitive(prim, x, y, z, scale=1.0, yaw=0.0):
    """Return a world-space copy of a TexturedPrimitive."""
    out = prim.vertices.copy()
    out[:, :3] *= float(scale)
    if yaw:
        cs, sn = cos(yaw), sin(yaw)
        for col in (0, 3, 8):
            ox = out[:, col].copy()
            oz = out[:, col + 2].copy()
            out[:, col] = ox * cs - oz * sn
            out[:, col + 2] = ox * sn + oz * cs
    out[:, :3] += (float(x), float(y), float(z))
    return TexturedPrimitive(
        vertices=out,
        base_color_image=prim.base_color_image,
        normal_image=prim.normal_image,
        emissive_image=prim.emissive_image,
        base_factor=prim.base_factor,
        emissive_factor=prim.emissive_factor,
        roughness=prim.roughness,
        allow_cutaway=prim.allow_cutaway,
        mean_color=prim.mean_color,
    )


def pbr_to_shadow_gi_vertices(prim):
    """Convert a world-space TexturedPrimitive into (N, 12) vertices for shadows and voxel GI."""
    v = prim.vertices
    out = np.empty((len(v), 12), dtype="f4")
    out[:, 0:3] = v[:, 0:3]
    out[:, 3:6] = v[:, 3:6]
    out[:, 6:8] = v[:, 6:8]
    out[:, 8:11] = prim.mean_color
    out[:, 11] = 7.0  # SOLID material ID so voxel GI uses mean_color cleanly
    return out


def write_glb(path, vertices_12f, name="zhuying_model"):
    """Export an (N, 12) engine mesh grouped by material ID as a valid glTF 2.0 .glb asset."""
    arr = np.asarray(vertices_12f, dtype="f4").reshape(-1, 12)
    mat_ids = sorted(set(int(round(m)) for m in arr[:, 11]))

    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    materials = []
    primitives = []

    def push_array(a, target=34962, acc_type="VEC3", comp_type=5126, record_minmax=False):
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        raw = np.ascontiguousarray(a).tobytes()
        bin_chunks.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": len(a),
            "type": acc_type,
        }
        if record_minmax and len(a):
            acc["min"] = [float(v) for v in a.min(axis=0)]
            acc["max"] = [float(v) for v in a.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    for mat_idx, mid in enumerate(mat_ids):
        sub = arr[np.round(arr[:, 11]).astype(int) == mid]
        if len(sub) == 0:
            continue
        pos_acc = push_array(sub[:, 0:3].astype("f4"), acc_type="VEC3", record_minmax=True)
        norm_acc = push_array(sub[:, 3:6].astype("f4"), acc_type="VEC3")
        uv_acc = push_array(sub[:, 6:8].astype("f4"), acc_type="VEC2")
        col_acc = push_array(sub[:, 8:11].astype("f4"), acc_type="VEC3")
        materials.append({
            "name": f"mat_{mid}",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85},
            "extras": {"zhuying_material": mid},
        })
        primitives.append({
            "attributes": {"POSITION": pos_acc, "NORMAL": norm_acc, "TEXCOORD_0": uv_acc, "COLOR_0": col_acc},
            "material": mat_idx,
        })

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "Zhuying Hanjiang 3D Asset Builder"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": primitives}],
        "materials": materials,
        "buffers": [{"byteLength": len(bin_chunks)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_chunks), 0x004E4942)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + json_hdr + json_bytes + bin_hdr + bytes(bin_chunks))


def ensure_builtin_models():
    """Generate high-detail built-in Chinese architectural .glb models if absent."""
    from zhuying.world.geometry import Mesh
    from zhuying.world.scenery3d import BRONZE, GRANITE, LACQUER, MASONRY, TILE, spar

    MODELS.mkdir(parents=True, exist_ok=True)

    lantern_path = MODELS / "stone_lantern.glb"
    if not lantern_path.exists():
        m = Mesh()
        m.prism(0.0, 0.0, 0.0, 0.44, 0.44, 0.14, 6, GRANITE, (0.82, 0.84, 0.80), top=0.90)
        m.prism(0.0, 0.14, 0.0, 0.34, 0.34, 0.12, 6, GRANITE, (0.86, 0.87, 0.83), top=0.84)
        m.prism(0.0, 0.26, 0.0, 0.15, 0.15, 0.86, 8, MASONRY, (0.88, 0.89, 0.85), top=0.92)
        m.prism(0.0, 1.10, 0.0, 0.24, 0.24, 0.14, 6, GRANITE, (0.84, 0.86, 0.82), top=1.22)
        for i in range(6):
            ang = i * pi / 3.0
            px, pz = 0.21 * cos(ang), 0.21 * sin(ang)
            spar(m, (px, 1.24, pz), (px, 1.66, pz), 0.032, 0.028, GRANITE, (0.85, 0.86, 0.82), sides=5)
        m.prism(0.0, 1.30, 0.0, 0.12, 0.12, 0.30, 6, 15, (1.0, 0.82, 0.44), top=1.0)
        for i in range(6):
            a0, a1 = i * pi / 3.0, (i + 1) * pi / 3.0
            for ring in range(4):
                t0, t1 = ring / 4.0, (ring + 1) / 4.0
                r0 = 0.48 * (1.0 - t0 * 0.82)
                r1 = 0.48 * (1.0 - t1 * 0.82)
                y0 = 1.66 + 0.34 * (t0 ** 1.35) + (0.045 if ring == 0 else 0.0)
                y1 = 1.66 + 0.34 * (t1 ** 1.35)
                p00 = (r0 * cos(a0), y0, r0 * sin(a0))
                p10 = (r0 * cos(a1), y0, r0 * sin(a1))
                p11 = (r1 * cos(a1), y1, r1 * sin(a1))
                p01 = (r1 * cos(a0), y1, r1 * sin(a0))
                m.quad((p00, p10, p11, p01), TILE, (0.74, 0.80, 0.83))
        m.prism(0.0, 1.98, 0.0, 0.09, 0.09, 0.16, 8, BRONZE, (0.78, 0.65, 0.36), top=0.25)
        write_glb(lantern_path, np.asarray(m.data, dtype="f4").reshape(-1, 12), "stone_lantern")

    stele_path = MODELS / "sword_stele.glb"
    if not stele_path.exists():
        m = Mesh()
        m.box(0.0, 0.0, 0.0, 1.85, 0.22, 1.15, GRANITE, (0.76, 0.80, 0.82))
        m.box(0.0, 0.22, 0.0, 1.48, 0.24, 0.86, MASONRY, (0.82, 0.86, 0.88))
        m.box(0.0, 0.46, 0.0, 0.96, 2.15, 0.32, GRANITE, (0.78, 0.84, 0.87))
        for sx in (-0.50, 0.50):
            m.box(sx, 0.46, 0.0, 0.10, 2.08, 0.38, MASONRY, (0.70, 0.76, 0.80))
        m.box(0.0, 2.58, 0.0, 1.14, 0.26, 0.44, GRANITE, (0.74, 0.80, 0.84))
        m.prism(0.0, 2.84, 0.0, 0.56, 0.26, 0.28, 6, GRANITE, (0.76, 0.82, 0.86), top=0.42)
        m.box(0.0, 0.82, 0.18, 0.09, 1.38, 0.04, BRONZE, (0.86, 0.74, 0.42))
        m.box(0.0, 1.08, 0.19, 0.36, 0.07, 0.05, BRONZE, (0.90, 0.76, 0.40))
        write_glb(stele_path, np.asarray(m.data, dtype="f4").reshape(-1, 12), "sword_stele")

    post_path = MODELS / "bridge_post.glb"
    if not post_path.exists():
        m = Mesh()
        m.box(0.0, 0.0, 0.0, 0.30, 0.18, 0.30, GRANITE, (0.85, 0.85, 0.81))
        m.box(0.0, 0.18, 0.0, 0.22, 0.82, 0.22, MASONRY, (0.90, 0.89, 0.84))
        m.box(0.0, 1.00, 0.0, 0.28, 0.09, 0.28, GRANITE, (0.84, 0.84, 0.80))
        m.prism(0.0, 1.09, 0.0, 0.12, 0.12, 0.18, 8, MASONRY, (0.92, 0.90, 0.84), top=0.45)
        write_glb(post_path, np.asarray(m.data, dtype="f4").reshape(-1, 12), "bridge_post")

    censer_path = MODELS / "bronze_censer.glb"
    if not censer_path.exists():
        m = Mesh()
        for i in range(3):
            ang = i * 2.0 * pi / 3.0
            lx, lz = 0.26 * cos(ang), 0.26 * sin(ang)
            spar(m, (lx * 1.15, 0.0, lz * 1.15), (lx * 0.85, 0.42, lz * 0.85), 0.055, 0.048, BRONZE, (0.72, 0.60, 0.34), sides=6)
        m.prism(0.0, 0.38, 0.0, 0.38, 0.38, 0.46, 10, BRONZE, (0.68, 0.58, 0.34), top=1.08)
        m.prism(0.0, 0.84, 0.0, 0.43, 0.43, 0.08, 10, BRONZE, (0.82, 0.68, 0.38), top=0.95)
        for sx in (-0.42, 0.42):
            m.box(sx, 0.84, 0.0, 0.07, 0.26, 0.14, BRONZE, (0.80, 0.66, 0.36))
        m.box(0.0, -0.02, 0.0, 0.86, 0.08, 0.86, LACQUER, (0.64, 0.24, 0.18))
        write_glb(censer_path, np.asarray(m.data, dtype="f4").reshape(-1, 12), "bronze_censer")
