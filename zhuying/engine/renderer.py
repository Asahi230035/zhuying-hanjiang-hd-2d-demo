"""Native OpenGL 4.1 Core deferred/forward HD-2D renderer."""
from dataclasses import dataclass
from math import cos, exp, hypot, sin
import json
from pathlib import Path

import numpy as np
import pygame as pg
from PIL import Image, ImageFilter

from zhuying.engine import gl_native as gl
from zhuying.engine.camera import look_at, orthographic, unit
from zhuying.engine.effects import Art, CYAN, FIRE, xyz
from zhuying.engine.irradiance import DiffuseVolume, volume_bounds, voxel_materials
from zhuying.engine.local_shadows import PointShadows, triangle_bounds
from zhuying.engine.model3d import (
    ensure_builtin_models, load_asset, pbr_to_shadow_gi_vertices, place_model, place_pbr_primitive,
)
from zhuying.paths import ASSETS, DATA, SHADERS
from zhuying.world.geometry import Mesh, STREET_WIDTH, WATER_PLANTS, build, ferry_mesh
from zhuying.world.maps import (
    FERRY_DECK_X, FERRY_NORTH, FERRY_SOUTH, MOORED_SCALE, PLANK_DECK_Y,
    PLANK_LENGTH, PLANK_THICKNESS, PLANK_TIP_Y, WORLDS, apron_tip, ferry_position,
)
from zhuying.world.region import REGION
from zhuying.world.scenery3d import CRAFT, PAINTED, PaintedModel, crown, dressed_prop

MATERIALS = "moss earth paving wood roof plaster cliff".split()
OPAQUE = gl.DEPTH_TEST
ALPHA = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
ADDITIVE = (gl.SRC_ALPHA, gl.ONE)

DEBUG_PASS_NAMES = {
    0: "Final HD-2D (ACES + Bokeh DoF + Bloom)",
    1: "G-Buffer Albedo",
    2: "G-Buffer World Normals",
    3: "Linear Depth",
    4: "Bilateral SSAO",
    5: "Voxel Indirect GI (4-Bounce)",
}


@dataclass
class ActorView:
    frame: str
    x: float
    y: float
    z: float
    size: float
    flip: bool = False
    opacity: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)
    lean: float = 0.0
    width: float = 1.0
    depth_scale: float = 1.0
    squash: float = 1.0


class Atlas:
    def __init__(self, ctx):
        cache = ASSETS / "cache"
        manifest = json.loads((cache / "atlas.json").read_text(encoding="utf-8"))
        width, height = manifest["size"]
        if max(width, height) > ctx.info["GL_MAX_TEXTURE_SIZE"]:
            raise RuntimeError("Sprite atlas exceeds this device's texture limit")
        self.frames = manifest["frames"]
        self.canopies = json.loads((DATA / "canopies.json").read_text(encoding="utf-8"))
        self.pivots = json.loads((DATA / "pose_pivots.json").read_text(encoding="utf-8"))
        for field, suffix in (("texture", "color"), ("normals", "normal")):
            texture = ctx.texture_array((width, height, len(manifest["layers"])), 4)
            for layer, name in enumerate(manifest["layers"]):
                with Image.open(cache / f"{name}_{suffix}.png") as im:
                    texture.write(im.tobytes(), viewport=(0, 0, layer, width, height, 1))
            texture.filter = gl.LINEAR, gl.LINEAR
            texture.set_wrap(False, False)
            setattr(self, field, texture)
        with np.load(cache / "relief_meshes.npz") as archive:
            verts = archive["vertices"]
            indices = archive["indices"]
        self.actor_models = dict(zip(manifest["keys"], verts))
        self.indices = indices
        with np.load(cache / "voxel_samples.npz") as archive:
            self.voxel_samples = {k: (v[:, :3], v[:, 3:]) for k, v in archive.items()}

    def release(self):
        self.texture.release()
        self.normals.release()

    def water_decal(self, out, name, x, y, z, width, angle):
        u, v, s, t, w, h, _ = self.frames[name]
        for i, j in ((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)):
            dx, dz = (i - 0.5) * width, (j - 0.5) * width * h / w
            out.extend((
                x + dx * cos(angle) - dz * sin(angle), y, z + dx * sin(angle) + dz * cos(angle),
                u + (s - u) * i, t + (v - t) * j, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
            ))

    def quad(self, out, name, x, y, z, h, *, flip=False, opacity=1.0, tint=(1.0, 1.0, 1.0),
             sway=0.0, phase=0.0, lean=0.0, yaw=0.0):
        u, v, s, t, width, height, foot = self.frames[name]
        scale = h / height
        left, right = -foot * scale, (width - foot) * scale
        if flip:
            u, s = s, u
            left, right = -right, -left
        sn, cs = sin(yaw), cos(yaw)
        p = (
            (x + left * cs, y, z + left * sn, u, v, 0.0, phase),
            (x + right * cs, y, z + right * sn, s, v, 0.0, phase),
            (x + right * cs + lean, y + h, z + right * sn - 0.12 * h, s, t, sway, phase),
            (x + left * cs + lean, y + h, z + left * sn - 0.12 * h, u, t, sway, phase),
        )
        for i in (0, 1, 2, 0, 2, 3):
            a, b, c, j, k, m, n = p[i]
            if name == "silklights_plant":
                m = sway - m
            out.extend((a, b, c, j, k, *tint, opacity, m, n))


class PbrBatch:
    """GPU resources for one embedded-texture glTF 2.0 PBR primitive batch."""

    def __init__(self, ctx, program, prim, anisotropy=1.0):
        self.base_factor = prim.base_factor
        self.emissive_factor = prim.emissive_factor
        self.roughness = prim.roughness
        self.allow_cutaway = prim.allow_cutaway
        self.triangle_count = len(prim.vertices) // 3
        self.buf = ctx.buffer(np.ascontiguousarray(prim.vertices, dtype="f4"))
        self.vao = ctx.vertex_array(
            program,
            [(self.buf, "3f 3f 2f 4f 3f", "in_pos", "in_normal", "in_uv", "in_tangent", "in_color")],
        )
        self.base_tex = self._upload(ctx, prim.base_color_image, pixel_art=True, anisotropy=anisotropy)
        self.norm_tex = self._upload(ctx, prim.normal_image, pixel_art=False, anisotropy=anisotropy)
        self.emis_tex = self._upload(ctx, prim.emissive_image, pixel_art=True, anisotropy=anisotropy)

    @staticmethod
    def _upload(ctx, image, pixel_art=True, anisotropy=1.0):
        if image is None:
            return None
        rgba = image.convert("RGBA")
        tex = ctx.texture(rgba.size, 4, rgba.tobytes(), alignment=1)
        tex.build_mipmaps()
        tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.NEAREST if pixel_art else gl.LINEAR)
        tex.set_wrap(True, True)
        if anisotropy > 1.0:
            tex.anisotropy = anisotropy
        return tex

    def release(self):
        self.vao.release()
        self.buf.release()
        for tex in (self.base_tex, self.norm_tex, self.emis_tex):
            if tex is not None:
                tex.release()


class GpuWorld:
    def __init__(self, ctx, world, programs, atlas, material_colors, audit=False):
        raw, plants, self.lights = build(world)
        pbr_world_prims = []

        # 1. Optional Blender-sculpted terrain override: zhuying/assets/models/map_<index>_terrain.glb
        custom_terrain = load_asset(f"map_{world.index}_terrain", allow_cutaway=False)
        if custom_terrain is not None and custom_terrain.has_geometry:
            if len(custom_terrain.engine_vertices) > 0:
                raw = np.concatenate((raw, custom_terrain.engine_vertices.ravel()))
            pbr_world_prims.extend(custom_terrain.pbr_primitives)

        # 2. Optional additive whole-map Blender overlay: zhuying/assets/models/map_<index>.glb
        custom_map = load_asset(f"map_{world.index}", allow_cutaway=True)
        if custom_map is not None and custom_map.has_geometry:
            if len(custom_map.engine_vertices) > 0:
                raw = np.concatenate((raw, custom_map.engine_vertices.ravel()))
            pbr_world_prims.extend(custom_map.pbr_primitives)

        self.plots = self.planting_mask(ctx, world, plants)
        if audit:
            self.audit_boats = []
            self.audit_mesh = []
            self.audit_leaves = []
            audit_pbr_props = []
        leaf_owner = {}
        static_vertices = raw.size // 12
        details, prepared = Mesh(), []
        canopies = atlas.canopies
        custom_kinds = set(PAINTED) | {
            "bridge", "stone_lantern", "sword_stele", "bronze_censer",
            "bridge_post", "teatable", "archives", "watchshed", "indoor_furniture",
        }
        for i, (kind, x, y, z, size, yaw) in enumerate(plants):
            if audit:
                first = static_vertices + len(details.data) // 12
            if kind.endswith("_regional"):
                prepared.append((kind[:-9], x, y, z, size, yaw))
                continue
            if kind in ("bamboo", "ginkgo", "camphor", "old_pine", "willowtree", "cherry", "cherry_young"):
                first_leaf = len(prepared)
                crown(details, prepared, kind, x, y, z, size, world.index * 1019 + i)
                for patch, dx, dy, dz, factor in canopies[kind]:
                    prepared.append((patch, x + dx * size, y + dy * size, z + dz * size, size * factor, dz))
                if audit and kind.startswith("cherry"):
                    owner = (kind, x, z)
                    self.audit_mesh.append((owner, first, static_vertices + len(details.data) // 12 - first))
                    leaf_owner.update((n, owner) for n in range(first_leaf, len(prepared)))
                continue
            if kind == "ferry":
                ferry_asset = load_asset("ferry")
                if ferry_asset is not None and ferry_asset.has_geometry:
                    sc = size * MOORED_SCALE
                    pbr_start = len(pbr_world_prims)
                    if len(ferry_asset.engine_vertices) > 0:
                        placed = place_model(ferry_asset.engine_vertices, x, y, z, scale=sc, yaw=yaw)
                        details.data.extend(placed.ravel().tolist())
                    for prim in ferry_asset.pbr_primitives:
                        pbr_world_prims.append(place_pbr_primitive(prim, x, y, z, scale=sc, yaw=yaw))
                    if audit:
                        self.audit_boats.append((x, z, first, static_vertices + len(details.data) // 12 - first, pbr_start, len(pbr_world_prims)))
                else:
                    hull = ferry_mesh().reshape(-1, 12).copy()
                    hull[:, :3] *= size * MOORED_SCALE
                    hull[:, :3] += (x, y, z)
                    if audit:
                        self.audit_boats.append((x, z, first, len(hull)))
                    details.data.extend(hull.flatten().tolist())
                continue
            # 3. Automatic per-prop Blender .glb override (e.g. zhuying/assets/models/house.glb)
            custom_prop = load_asset(kind) if kind in custom_kinds else None
            if custom_prop is not None and custom_prop.has_geometry:
                pbr_start = len(pbr_world_prims)
                if len(custom_prop.engine_vertices) > 0:
                    placed = place_model(custom_prop.engine_vertices, x, y, z, scale=size, yaw=yaw)
                    details.data.extend(placed.ravel().tolist())
                for prim in custom_prop.pbr_primitives:
                    pbr_world_prims.append(place_pbr_primitive(prim, x, y, z, scale=size, yaw=yaw))
                if audit:
                    eng_count = static_vertices + len(details.data) // 12 - first
                    if eng_count:
                        self.audit_mesh.append(((kind, x, z), first, eng_count))
                    if len(pbr_world_prims) > pbr_start:
                        audit_pbr_props.append(((kind, x, z), pbr_start, len(pbr_world_prims)))
                continue
            if kind not in PAINTED or kind in ("oilumbrella", "quayflower"):
                prepared.append((kind, x, y, z, size, yaw))
                continue
            w, h = atlas.frames[kind + "_plant"][4:6]
            width = STREET_WIDTH.get(kind, w / h) * size
            if yaw:
                rotated = Mesh()
                model = PaintedModel(rotated, kind, 0.0, 0.0, 0.0, width, width * h / w)
            else:
                model = PaintedModel(details, kind, x, y, z, width, width * h / w)
            if kind in ("wall", "quay", "censer", "cargo", "crag", "bankrocks", "swordrock",
                        "herbshop", "moon_entry", "dye_rack", "kiln", "portload", "gardenbed"):
                dressed_prop(model, kind)
            elif kind in ("paifang", "bellcourt", "lakepavilion", "lookout"):
                model.open_structure(kind)
            elif kind in ("medicine", "foodstall"):
                model.stall()
            else:
                model.shell(kind)
            if yaw:
                chunk = np.asarray(rotated.data, dtype="f4").reshape(-1, 12)
                cs, sn = cos(yaw), sin(yaw)
                for column in (0, 3):
                    ox = chunk[:, column].copy()
                    oz = chunk[:, column + 2].copy()
                    chunk[:, column] = ox * cs - oz * sn
                    chunk[:, column + 2] = ox * sn + oz * cs
                chunk[:, :3] += (x, y, z)
                details.data.extend(chunk.ravel())
            if audit:
                self.audit_mesh.append(((kind, x, z), first, static_vertices + len(details.data) // 12 - first))
        plants = prepared
        if details.data:
            raw = np.concatenate((raw, np.asarray(details.data, dtype="f4")))

        aniso = min(8.0, ctx.max_anisotropy)
        # Merge PBR primitives sharing identical material & texture content across all .glb assets
        import hashlib
        def _img_sig(im):
            if im is None:
                return None
            sig = getattr(im, "_zhuying_sig", None)
            if sig is None:
                sig = (im.size, hashlib.blake2b(im.tobytes(), digest_size=12).digest())
                im._zhuying_sig = sig
            return sig
        merged_groups = {}
        for prim in pbr_world_prims:
            key = (
                _img_sig(prim.base_color_image), _img_sig(prim.normal_image), _img_sig(prim.emissive_image),
                prim.base_factor, prim.emissive_factor, prim.roughness, prim.allow_cutaway,
            )
            if key not in merged_groups:
                merged_groups[key] = [prim, [prim.vertices]]
            else:
                merged_groups[key][1].append(prim.vertices)
        from zhuying.engine.model3d import TexturedPrimitive
        merged_prims = [
            TexturedPrimitive(
                vertices=np.concatenate(verts, axis=0) if len(verts) > 1 else verts[0],
                base_color_image=proto.base_color_image,
                normal_image=proto.normal_image,
                emissive_image=proto.emissive_image,
                base_factor=proto.base_factor,
                emissive_factor=proto.emissive_factor,
                roughness=proto.roughness,
                allow_cutaway=proto.allow_cutaway,
                mean_color=proto.mean_color,
            )
            for proto, verts in merged_groups.values()
        ]
        self.pbr_batches = [PbrBatch(ctx, programs["pbr_mesh"], prim, anisotropy=aniso) for prim in merged_prims]
        self.mesh_vertex_count = raw.size // 12

        # Append shadow/GI proxy geometry for all embedded-texture PBR batches so they cast
        # directional PCSS shadows, 6-slot point shadows, and bounce light in 3D Voxel GI.
        if pbr_world_prims:
            proxy_chunks = [pbr_to_shadow_gi_vertices(p).ravel() for p in pbr_world_prims]
            if audit:
                pbr_offsets = [self.mesh_vertex_count]
                for chunk in proxy_chunks:
                    pbr_offsets.append(pbr_offsets[-1] + len(chunk) // 12)
                for owner, s_idx, e_idx in audit_pbr_props:
                    self.audit_mesh.append((owner, pbr_offsets[s_idx], pbr_offsets[e_idx] - pbr_offsets[s_idx]))
                resolved_boats = []
                for entry in self.audit_boats:
                    if len(entry) == 6:
                        bx, bz, _ef, _ec, ps, pe = entry
                        resolved_boats.append((bx, bz, pbr_offsets[ps], pbr_offsets[pe] - pbr_offsets[ps]))
                    else:
                        resolved_boats.append(entry)
                self.audit_boats = resolved_boats
            pbr_proxy = np.concatenate(proxy_chunks)
            combined_raw = np.concatenate((raw, pbr_proxy))
        else:
            combined_raw = raw

        self.triangle_count = combined_raw.size // 36
        self.volume_dims, self.volume_origin = volume_bounds(world)
        self.voxels = voxel_materials(ctx, combined_raw, plants, atlas, material_colors, self.volume_dims, self.volume_origin)
        ground = np.full((world.depth, world.width, 3), -20.0, dtype="f4")
        for (x, z), cell in world.cells.items():
            ground[z, x, :2] = (6 if world.night and cell.kind == 0 else cell.kind, cell.y)
        water = (ground[:, :, 0] < 0) | (ground[:, :, 1] <= world.water_y)
        bank = Image.fromarray(np.uint8(water) * 255).filter(ImageFilter.GaussianBlur(2.4))
        low = np.clip(1.0 - (ground[:, :, 1] - world.water_y - 0.3) / 1.15, 0.0, 1.0)
        wet_base = 0.0 if getattr(world, "indoor", False) else (0.16 if world.index == 3 else 0.08 if world.index == 0 else 0.06)
        ground[:, :, 2] = np.clip(np.asarray(bank) * (0.011 * low) + wet_base, 0.0, 1.0)
        self.ground = ctx.texture((world.width, world.depth), 3, ground.tobytes(), dtype="f4")
        self.ground.filter = gl.LINEAR, gl.LINEAR
        self.ground.set_wrap(False, False)
        self.mesh_bounds = triangle_bounds(combined_raw, 12)
        self.flexible_mesh = np.isin(combined_raw.reshape(-1, 3, 12)[:, 0, 11], (12.0, 13.0, 14.0, 35.0))
        if world.index == 0:
            tri = combined_raw.reshape(-1, 3, 12)
            center = tri[:, :, :3].mean(axis=1)
            bx, bz = getattr(world, "anchors", {}).get("bell", (61.5, 11.5))
            self.flexible_mesh |= np.isin(tri[:, 0, 11], (54.0, 28.0)) & (np.linalg.norm(center[:, (0, 2)] - (bx, bz), axis=1) < 1.8)
        self.mesh = ctx.buffer(combined_raw)
        self.mesh_vao = ctx.vertex_array(
            programs["mesh"], [(self.mesh, "3f 3f 2f 3f 1f", "in_pos", "in_normal", "in_uv", "in_tint", "in_material")]
        )
        self.shadow_vao = ctx.vertex_array(
            programs["shadow"], [(self.mesh, "3f 12x 2f 12x 1f", "in_pos", "in_uv", "in_material")]
        )
        foliage = []
        for leaf_index, (kind, x, y, z, size, yaw) in enumerate(plants):
            frame = f"{kind}_plant"
            if frame not in atlas.frames:
                continue
            tint = (1.0, 1.0, 1.0)
            if kind == "bamboo":
                tint = (0.88, 0.95, 0.84)
            if world.night:
                tint = tuple(c * 0.84 for c in tint)
            if kind in WATER_PLANTS:
                atlas.water_decal(foliage, frame, x, y, z, size, yaw)
                continue
            sway = (
                min(0.14, size * 0.024)
                if kind.endswith("leaf") or "_crown" in kind or kind in ("silklights", "grass", "shrub", "tuft", "reeds", "willow")
                else 0.0
            )
            atlas.quad(
                foliage, frame, x, y - 0.025, z, size, tint=tint,
                sway=sway, phase=x * 0.71 + z * 1.13, yaw=yaw if kind.endswith("leaf") else yaw * 0.28,
            )
            if audit and leaf_index in leaf_owner:
                self.audit_leaves.append((leaf_owner[leaf_index], len(foliage) // 11 - 6, 6))
        foliage_arr = np.asarray(foliage, dtype="f4")
        self.foliage_bounds = triangle_bounds(foliage_arr, 11)
        self.foliage = ctx.buffer(foliage_arr)
        self.foliage_vao = ctx.vertex_array(
            programs["sprite"], [(self.foliage, "3f 2f 4f 2f", "in_pos", "in_uv", "in_tint", "in_wind")]
        )
        self.foliage_shadow = ctx.vertex_array(
            programs["shadow_sprite"], [(self.foliage, "3f 2f 4f 2f", "in_pos", "in_uv", "in_tint", "in_wind")]
        )

    def release(self):
        for batch in self.pbr_batches:
            batch.release()
        self.pbr_batches.clear()
        self.plots.release()
        self.ground.release()
        for tex in self.voxels:
            tex.release()
        self.mesh_vao.release()
        self.shadow_vao.release()
        self.mesh.release()
        self.foliage_vao.release()
        self.foliage_shadow.release()
        self.foliage.release()

    @staticmethod
    def planting_mask(ctx, world, plants):
        scale = 4
        mask = np.zeros((world.depth * scale, world.width * scale, 4), dtype="u1")
        if world.index == 3:
            mask[22 * scale : 31 * scale, 12 * scale : 46 * scale, 0] = 255
            mask[5 * scale : 17 * scale, 31 * scale : 48 * scale, 1] = 255
        if world.index == 0:
            mask[17 * scale : 24 * scale, 22 * scale : 31 * scale, 1] = 190
        for kind, x, _, z, size, _yaw in plants:
            if kind.endswith("_regional"):
                kind = kind[:-9]
            if kind not in ("cherry", "cherry_young", "bamboo", "camphor", "old_pine", "tea_bush", "fernlog"):
                continue
            channel = 3 if kind.startswith("cherry") else 2
            radius = max(1.0, size * 0.71) * scale
            cx, cz = x * scale, z * scale
            x0, x1 = max(0, int(cx - radius)), min(mask.shape[1], int(cx + radius) + 1)
            z0, z1 = max(0, int(cz - radius)), min(mask.shape[0], int(cz + radius) + 1)
            if x1 <= x0 or z1 <= z0:
                continue
            zz, xx = np.mgrid[z0:z1, x0:x1]
            cover = np.clip(1.0 - ((xx + 0.5 - cx) ** 2 + (zz + 0.5 - cz) ** 2) / (radius * radius), 0, 1)
            dst = mask[z0:z1, x0:x1, channel]
            np.maximum(dst, (cover * 255).astype("u1"), out=dst)
        tex = ctx.texture((mask.shape[1], mask.shape[0]), 4, mask.tobytes())
        tex.filter = gl.LINEAR, gl.LINEAR
        tex.set_wrap(False, False)
        return tex


class Renderer:
    def __init__(self, camera, internal, audit_layout=False, gl_debug=False):
        ensure_builtin_models()
        self.ctx = gl.GLContext(debug=gl_debug)
        self.camera = camera
        self.size = tuple(internal)
        self.programs = {}
        includes = {
            f: (SHADERS / f).read_text(encoding="utf-8")
            for f in ("point_visibility.glsl", "daylight.glsl", "wind.glsl", "sun_pcss.glsl")
        }
        shader_specs = [
            ("mesh", "mesh", "mesh"),
            ("pbr_mesh", "pbr_mesh", "pbr_mesh"),
            ("sprite", "sprite", "sprite"),
            ("shadow", "shadow", "shadow"),
            ("shadow_sprite", "sprite", "shadow_sprite"),
            ("light", "fullscreen", "light"),
            ("water", "fullscreen", "water"),
            ("fx", "fx", "fx"),
            ("bloom", "fullscreen", "bloom"),
            ("post", "fullscreen", "post"),
            ("ui", "fullscreen", "ui"),
            ("sun_mask", "fullscreen", "sun_mask"),
            ("ao_blur", "fullscreen", "ao_blur"),
            ("dof_coc", "fullscreen", "dof_coc"),
            ("dof_bokeh", "fullscreen", "dof_bokeh"),
            ("occlusion", "fullscreen", "occlusion"),
            ("shafts", "fullscreen", "shafts"),
            ("rain", "rain", "rain"),
            ("inject", "fullscreen", "inject"),
            ("propagate", "fullscreen", "propagate"),
        ]
        for name, vert, frag in shader_specs:
            fragment = (SHADERS / f"{frag}.frag").read_text(encoding="utf-8")
            for filename, source in includes.items():
                fragment = fragment.replace(f'#include "{filename}"', source)
            vertex = (SHADERS / f"{vert}.vert").read_text(encoding="utf-8").replace('#include "wind.glsl"', includes["wind.glsl"])
            self.programs[name] = self.ctx.program(vertex, fragment, name=name)
        self.quads = {
            name: self.ctx.vertex_array(self.programs[name], [])
            for name in (
                "light", "water", "bloom", "post", "ui", "occlusion", "shafts",
                "rain", "inject", "propagate", "ao_blur", "dof_coc", "dof_bokeh", "sun_mask",
            )
        }
        material = [Image.open(ASSETS / "textures" / "terrain" / f"{name}.png").convert("RGB").tobytes() for name in MATERIALS]
        self.materials = self.ctx.texture_array((512, 512, len(material)), 3, b"".join(material))
        self.materials.build_mipmaps()
        self.materials.filter = gl.LINEAR_MIPMAP_LINEAR, gl.NEAREST
        self.atlas = Atlas(self.ctx)
        self.garden = self.material_array(
            [ASSETS / "textures" / (key + ".png") for key in ("quay_cobble", "alley_brick", "forest_soil", "petal_moss")],
            side=512,
        )
        filtering = min(8.0, self.ctx.max_anisotropy)
        if filtering > 1.0:
            self.garden.anisotropy = self.materials.anisotropy = filtering
        self.craft = self.material_array([ASSETS / "textures" / "craft" / f"{n}.png" for n in CRAFT])
        painted_dir = ASSETS / "textures" / "painted"
        self.painted = self.material_array([painted_dir / f"{n}.png" for n in PAINTED], True)
        self.altar = self.load_scenic_texture("altar")
        self.waterbed = self.load_scenic_texture("riverbed")
        self.hills = self.load_scenic_texture("hills")
        self.hills.set_wrap(False, False)

        mean_colors = [np.frombuffer(m, "u1").reshape(-1, 3).mean(axis=0) / 255.0 for m in material]
        mean_colors.extend([(1.0, 1.0, 1.0)] * (48 + len(PAINTED) - len(mean_colors)))
        for base, names, folder in ((16, CRAFT, ASSETS / "textures" / "craft"), (48, PAINTED, painted_dir)):
            for i, n in enumerate(names):
                sample = np.asarray(Image.open(folder / f"{n}.png").convert("RGBA").resize((32, 32)))
                mask = sample[:, :, 3] > 128
                if np.any(mask):
                    mean_colors[base + i] = sample[:, :, :3][mask].mean(axis=0) / 255.0

        self.maps = {}
        self.map_colors = np.asarray(mean_colors, dtype="f4")
        self.audit_layout = audit_layout
        if audit_layout:
            for world in (*WORLDS.values(), REGION):
                self.scene(world)
        self.volume = DiffuseVolume(self.ctx)
        ferry_asset = load_asset("ferry")
        self.boat_pbr_batches = []
        if ferry_asset is not None and ferry_asset.has_geometry:
            aniso = min(8.0, self.ctx.max_anisotropy)
            self.boat_pbr_batches = [
                PbrBatch(self.ctx, self.programs["pbr_mesh"], prim, anisotropy=aniso)
                for prim in ferry_asset.pbr_primitives
            ]
            chunks = []
            if len(ferry_asset.engine_vertices) > 0:
                chunks.append(ferry_asset.engine_vertices.ravel())
            for prim in ferry_asset.pbr_primitives:
                chunks.append(pbr_to_shadow_gi_vertices(prim).ravel())
            hull_arr = np.concatenate(chunks) if chunks else ferry_mesh()
            self.boat_engine_count = len(ferry_asset.engine_vertices)
            hull = hull_arr.astype("f4").tobytes()
        else:
            hull_arr = ferry_mesh()
            self.boat_engine_count = hull_arr.size // 12
            hull = hull_arr.tobytes()
        plank = Mesh()
        plank.box(FERRY_DECK_X, 0.0, 0.0, 0.62, PLANK_THICKNESS, PLANK_LENGTH, 31, (0.94, 0.81, 0.60))
        self.plank = np.asarray(plank.data, dtype="f4").reshape(-1, 12)
        self.plank_offset = len(hull)
        self.boat = self.ctx.buffer(hull + self.plank.tobytes(), dynamic=True)
        self.boat_vao = self.ctx.vertex_array(
            self.programs["mesh"], [(self.boat, "3f 3f 2f 3f 1f", "in_pos", "in_normal", "in_uv", "in_tint", "in_material")]
        )
        self.boat_shadow = self.ctx.vertex_array(
            self.programs["shadow"], [(self.boat, "3f 12x 2f 12x 1f", "in_pos", "in_uv", "in_material")]
        )
        self.dynamic = self.ctx.buffer(reserve=1048576, dynamic=True)
        self.actor_vao = self.ctx.vertex_array(
            self.programs["sprite"], [(self.dynamic, "3f 2f 4f 2f", "in_pos", "in_uv", "in_tint", "in_wind")]
        )
        self.actor_shadow = self.ctx.vertex_array(
            self.programs["shadow_sprite"], [(self.dynamic, "3f 2f 4f 2f", "in_pos", "in_uv", "in_tint", "in_wind")]
        )
        self.fx_buffer = self.ctx.buffer(reserve=2097152, dynamic=True)
        self.fx_vao = self.ctx.vertex_array(
            self.programs["fx"], [(self.fx_buffer, "3f 2f 4f 1f", "in_pos", "in_uv", "in_ink", "in_style")]
        )
        self.light_tiles = self.ctx.texture((24, 14), 1, dtype="u4")
        self.light_tiles.filter = gl.NEAREST, gl.NEAREST
        self.box_signs = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype="f4")
        self.board = self.ctx.texture((9, 7), 4)
        self.board.filter = gl.NEAREST, gl.NEAREST
        self.white_1x1 = self.ctx.texture((1, 1), 4, b"\xff\xff\xff\xff")
        self.white_1x1.filter = gl.NEAREST, gl.NEAREST
        self.ui_tex = self.ctx.texture((1280, 720), 4)
        self.ui_tex.filter = gl.LINEAR, gl.LINEAR
        self.fast = False
        self.grades = self.make_grades()
        self.shadow_depth = self.depth((1440, 1440))
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_depth)
        self.light_matrix = np.eye(4, dtype="f4")
        self.shadow_time = -2.0
        self.shadow_focus = (-999.0, -999.0)
        self.shadow_map = None
        self.point_shadows = PointShadows(self)
        self.setup_targets()
        self.window = (1280, 720)
        self.drawable = (1280, 720)
        self.viewport = (0, 0, 1280, 720)
        self.fb_viewport = (0, 0, 1280, 720)
        self.set_window(pg.display.get_window_size())
        self.last_stats = {}

    def make_grades(self):
        b, g, r = np.mgrid[:16, :16, :16] / 15.0
        rgb = np.stack((r, g, b), axis=-1)
        lum = rgb @ np.array((0.23, 0.65, 0.12))
        grades = []
        palettes = (
            ((0.98, 1.035, 1.01), 1.03),
            ((0.94, 1.0, 1.09), 1.03),
            ((0.95, 1.018, 1.04), 0.90),
            ((1.05, 1.005, 0.95), 1.05),
            ((0.97, 1.01, 1.04), 0.94),
            ((1.018, 1.025, 0.985), 1.02),
            ((1.06, 1.00, 0.92), 1.04),
            ((1.02, 0.99, 0.94), 0.98),
        )
        for tint, saturation in palettes:
            pair = []
            for night in (0, 1):
                shadows = (1.0 - lum)[..., None] ** 2
                color = lum[..., None] + (rgb - lum[..., None]) * saturation
                color = color * np.array(tint) + shadows * rgb * (
                    np.array((-0.07, 0.03, 0.10)) if night else np.array((-0.024, 0.018, 0.035))
                )
                if night:
                    color += (rgb - 0.5) * 0.043 + rgb * lum[..., None] * np.array((0.035, 0.006, -0.029))
                tex = self.ctx.texture3d((16, 16, 16), 3, np.uint8(np.clip(color, 0, 1) * 255 + 0.5).tobytes())
                tex.filter = gl.LINEAR, gl.LINEAR
                tex.set_wrap(False, False, False)
                pair.append(tex)
            grades.append(pair)
        return grades

    def set_quality(self, fast):
        if self.fast == fast:
            return
        self.fast = fast
        self.shadow_fbo.release()
        self.shadow_depth.release()
        side = 960 if fast else 1440
        self.shadow_depth = self.depth((side, side))
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_depth)
        self.shadow_map = None

    def scene(self, world):
        if world.index not in self.maps:
            self.maps[world.index] = GpuWorld(self.ctx, world, self.programs, self.atlas, self.map_colors, self.audit_layout)
        return self.maps[world.index]

    def material_array(self, paths, alpha=False, side=None):
        mode = "RGBA" if alpha else "RGB"
        sides = side or (384 if alpha else 256)
        images = [
            Image.open(path).convert(mode).resize((sides, sides), Image.Resampling.LANCZOS)
            .transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()
            for path in paths
        ]
        tex = self.ctx.texture_array((sides, sides, len(images)), len(mode), b"".join(images))
        tex.build_mipmaps()
        tex.filter = gl.LINEAR_MIPMAP_LINEAR, gl.NEAREST
        return tex

    def load_scenic_texture(self, name):
        im = Image.open(ASSETS / "textures" / f"{name}.png").convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        tex = self.ctx.texture(im.size, 3, im.tobytes())
        tex.build_mipmaps()
        tex.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        return tex

    def target(self, size, hdr=True):
        tex = self.ctx.texture(size, 4, dtype="f2" if hdr else "f1")
        tex.set_wrap(False, False)
        tex.filter = gl.LINEAR, gl.LINEAR
        return tex

    def depth(self, size):
        tex = self.ctx.depth_texture(size)
        tex.set_wrap(False, False)
        tex.filter = gl.NEAREST, gl.NEAREST
        return tex

    def setup_targets(self):
        c = self.ctx
        size = self.size
        self.albedo, self.normals = self.target(size, False), self.target(size, False)
        self.albedo.filter = self.normals.filter = gl.NEAREST, gl.NEAREST
        self.depth_tex = self.depth(size)
        self.gbuffer = c.framebuffer((self.albedo, self.normals), self.depth_tex)
        self.lit, self.hdr = self.target(size), self.target(size)
        self.lit_fbo = c.framebuffer((self.lit,))
        self.hdr_fbo = c.framebuffer((self.hdr,))
        self.fx_fbo = c.framebuffer((self.hdr,), self.depth_tex)
        small = tuple(max(1, x // 2) for x in size)
        self.sun_mask = c.texture(small, 2, dtype="f2")
        self.sun_mask.set_wrap(False, False)
        self.sun_mask_fbo = c.framebuffer((self.sun_mask,))
        self.ao = c.texture(small, 1)
        self.ao.filter = gl.LINEAR, gl.LINEAR
        self.ao.set_wrap(False, False)
        self.ao_fbo = c.framebuffer((self.ao,))
        self.shafts = c.texture(small, 1, dtype="f2")
        self.shafts.set_wrap(False, False)
        self.shafts.filter = gl.LINEAR, gl.LINEAR
        self.shafts_fbo = c.framebuffer((self.shafts,))
        self.mirror = self.target(small)
        self.mirror_depth = self.depth(small)
        self.mirror_fbo = c.framebuffer((self.mirror,), self.mirror_depth)
        self.ao_tmp = c.texture(small, 1)
        self.ao_tmp.set_wrap(False, False)
        self.ao_tmp_fbo = c.framebuffer((self.ao_tmp,))
        self.coc = c.texture(small, 2, dtype="f2")
        self.coc.set_wrap(False, False)
        self.coc_fbo = c.framebuffer((self.coc,))
        self.far_blur, self.near_blur = self.target(small), self.target(small)
        self.blur_fbo = c.framebuffer((self.far_blur, self.near_blur))
        self.bloom_levels = []
        for level in range(1, 6):
            tex = self.target(tuple(max(1, x // (2 ** level)) for x in size))
            self.bloom_levels.append((tex, c.framebuffer((tex,))))
        self.output = self.target(size, False)
        self.output_fbo = c.framebuffer((self.output,))

    def set_window(self, logical_size, drawable_size=None):
        w, h = self.window = (max(1, int(logical_size[0])), max(1, int(logical_size[1])))
        if drawable_size is None:
            try:
                surf = pg.display.get_surface()
                dw, dh = surf.get_size() if surf is not None else (w, h)
            except Exception:
                dw, dh = w, h
        else:
            dw, dh = drawable_size
        self.drawable = (max(1, int(dw)), max(1, int(dh)))

        scale = min(w / 1280.0, h / 720.0)
        vw, vh = max(1, round(1280.0 * scale)), max(1, round(720.0 * scale))
        self.viewport = ((w - vw) // 2, (h - vh) // 2, vw, vh)

        fb_scale = min(self.drawable[0] / 1280.0, self.drawable[1] / 720.0)
        fvw, fvh = max(1, round(1280.0 * fb_scale)), max(1, round(720.0 * fb_scale))
        self.fb_viewport = ((self.drawable[0] - fvw) // 2, (self.drawable[1] - fvh) // 2, fvw, fvh)

    def unscale(self, point):
        x, y, w, h = self.viewport
        return (point[0] - x) * 1280.0 / max(1, w), (point[1] - (self.window[1] - y - h)) * 720.0 / max(1, h)

    def params(self, name, **vals):
        program = self.programs[name]
        for key, value in vals.items():
            program.set_uniform(f"u_{key}", value)

    def mats(self, name, view):
        self.params(name, view=view.T)

    @staticmethod
    def colors(game):
        dusk = game.dusk
        if getattr(game.world, "indoor", False):
            # Rich walnut dark corners vs luminous warm candle pools (逸剑风云决 indoor chiaroscuro)
            return ((-0.42, 0.82, -0.38), (0.48, 0.38, 0.26), (0.165, 0.132, 0.102), (0.018, 0.014, 0.011))
        if game.world.night:
            # Deep ink-indigo moonlit shadows vs crisp silver-cyan moonlight key
            return ((-0.42, 0.75, -0.42), (1.72, 2.35, 3.32), (0.072, 0.122, 0.205), (0.018, 0.044, 0.090))
        if game.index == 3:
            t = 1.0 - game.daylight
            blend = lambda day, night: tuple(x * (1.0 - t) + y * t for x, y in zip(day, night))
            return (
                blend((-0.64, 0.64, 0.36), (-0.72, 0.45, -0.42)),
                blend((5.45, 4.52, 3.22), (0.18, 0.24, 0.46)),
                blend((0.044, 0.072, 0.128), (0.030, 0.054, 0.106)),
                blend((0.072, 0.102, 0.122), (0.015, 0.028, 0.062)),
            )
        a, b = (5.25, 4.32, 3.02), (0.42, 0.66, 1.08)
        u, v = (0.056, 0.088, 0.148), (0.08, 0.13, 0.21)
        c, d = (0.096, 0.144, 0.112), (0.034, 0.060, 0.102)
        blend = lambda x, y: tuple(x[i] * (1.0 - dusk) + y[i] * dusk for i in range(3))
        return (blend((-0.78, 0.62, 0.12), (-0.84, 0.31, -0.29)), blend(a, b), blend(u, v), blend(c, d))

    def to_actor_buffer(self, actors):
        """Build crisp, undistorted HD-2D upright quads with per-pixel normal lighting."""
        if not actors:
            return 0
        out = []
        frames = self.atlas.frames
        pivots = self.atlas.pivots
        for a in actors:
            u, v, s, t, w, h, foot = frames[a.frame]
            scale = a.size
            if a.frame.startswith("hero_"):
                scale *= h / 80.0
            elif a.frame in pivots:
                norm = {"boss": 80.0, "wolf": 43.0, "boar": 46.0}.get(a.frame.split("_", 1)[0], 72.0)
                scale *= h / norm
            left = (-foot / h) * scale * a.width
            right = ((w - foot) / h) * scale * a.width
            if a.flip:
                u, s = s, u
                left, right = -right, -left
            y0 = a.y + 0.018
            y1 = y0 + scale
            top_lean = a.lean * scale
            top_z = a.z - 0.12 * scale
            r, g, b = a.tint
            op = a.opacity
            p0 = (a.x + left, y0, a.z, u, v, r, g, b, op, 0.0, 0.0)
            p1 = (a.x + right, y0, a.z, s, v, r, g, b, op, 0.0, 0.0)
            p2 = (a.x + right + top_lean, y1, top_z, s, t, r, g, b, op, 0.0, 0.0)
            p3 = (a.x + left + top_lean, y1, top_z, u, t, r, g, b, op, 0.0, 0.0)
            out.extend((p0, p1, p2, p0, p2, p3))
        data = np.asarray(out, dtype="f4")
        if data.nbytes > self.dynamic.size:
            self.dynamic.orphan(data.nbytes)
        self.dynamic.write(data)
        return len(data)

    def shadow_pass(self, game, scene, count, sun_dir):
        x, y, z = self.camera.focus
        if (
            0 <= game.time - self.shadow_time < 1 / 30
            and self.shadow_map == game.index
            and hypot(x - self.shadow_focus[0], z - self.shadow_focus[1]) < 0.46
        ):
            return
        focus = np.array((round(x * 20) / 20, y, round(z * 20) / 20))
        wide = game.index == 5 and game.road_overview
        view, _, _ = look_at(focus + np.asarray(sun_dir) * (75.0 if wide else 32.0), focus)
        self.light_matrix = orthographic(53.0 if wide else 18.8, 165.0 if wide else 76.0) @ view
        self.shadow_time, self.shadow_focus, self.shadow_map = game.time, (x, z), game.index
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        self.ctx.enable_only(OPAQUE)
        self.mats("shadow", self.light_matrix)
        self.params("shadow", shift=(0.0, 0.0, 0.0))
        scene.shadow_vao.render()
        if game.index == 3:
            self.params("shadow", shift=game.boat_position())
            self.boat_shadow.render()
        self.mats("shadow_sprite", self.light_matrix)
        self.params("shadow_sprite", time=game.time, atlas=0)
        self.atlas.texture.use(0)
        scene.foliage_shadow.render()
        if count:
            self.actor_shadow.render(vertices=count)

    def geometry_pass(self, scene, count, time, colors, reflect, height, boat, hero):
        sun_dir, sun, ambient, _fog = colors
        if reflect:
            self.mirror_fbo.use()
            self.mirror_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            matrix = self.camera.reflect(height)
        else:
            self.gbuffer.use()
            self.gbuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            matrix = self.camera.vp
        self.ctx.enable_only(OPAQUE)
        clearance = (0.0, 0.0, 0.0, 0.0)
        if hero is not None and not reflect:
            pixel = self.camera.project((hero.x, hero.y + hero.size * 0.5, hero.z), self.size)
            if pixel:
                foot = self.camera.project((hero.x, hero.y, hero.z), self.size)
                if foot:
                    clearance = (pixel[0], self.size[1] - pixel[1], hero.z, max(8.0, abs(foot[1] - pixel[1]) * 0.92))
        self.materials.use(0)
        scene.ground.use(2)
        self.altar.use(3)
        self.craft.use(4)
        self.painted.use(5)
        self.garden.use(6)
        scene.plots.use(7)
        self.params(
            "mesh",
            view=matrix.T, materials=0, reflect=reflect, water_y=height, shift=(0.0, 0.0, 0.0),
            clearance=clearance, ground=2, altar=3, craft=4, painted=5, garden=6, plots=7,
            sun_dir=sun_dir, sun=sun, ambient=ambient,
        )
        if scene.mesh_vertex_count:
            scene.mesh_vao.render(vertices=scene.mesh_vertex_count)
        if scene.pbr_batches:
            scene.ground.use(3)
            self.params(
                "pbr_mesh",
                view=matrix.T, shift=(0.0, 0.0, 0.0), ground=3, clearance=clearance,
                reflect=reflect, water_y=height, sun_dir=sun_dir, sun=sun, ambient=ambient,
                base_color=0, normal_map=1, emissive_map=2,
            )
            for batch in scene.pbr_batches:
                (batch.base_tex or self.white_1x1).use(0)
                (batch.norm_tex or self.white_1x1).use(1)
                (batch.emis_tex or self.white_1x1).use(2)
                self.params(
                    "pbr_mesh",
                    has_base_color=batch.base_tex is not None,
                    has_normal_map=batch.norm_tex is not None,
                    has_emissive_map=batch.emis_tex is not None,
                    base_factor=batch.base_factor,
                    emissive_factor=batch.emissive_factor,
                    roughness=batch.roughness,
                    allow_cutaway=batch.allow_cutaway,
                )
                batch.vao.render()
        if boat is not None:
            if self.boat_pbr_batches:
                scene.ground.use(3)
                self.params(
                    "pbr_mesh",
                    view=matrix.T, shift=boat, ground=3, clearance=clearance,
                    reflect=reflect, water_y=height, sun_dir=sun_dir, sun=sun, ambient=ambient,
                    base_color=0, normal_map=1, emissive_map=2,
                )
                for batch in self.boat_pbr_batches:
                    (batch.base_tex or self.white_1x1).use(0)
                    (batch.norm_tex or self.white_1x1).use(1)
                    (batch.emis_tex or self.white_1x1).use(2)
                    self.params(
                        "pbr_mesh",
                        has_base_color=batch.base_tex is not None,
                        has_normal_map=batch.norm_tex is not None,
                        has_emissive_map=batch.emis_tex is not None,
                        base_factor=batch.base_factor,
                        emissive_factor=batch.emissive_factor,
                        roughness=batch.roughness,
                        allow_cutaway=False,
                    )
                    batch.vao.render()
                self.params("mesh", shift=boat)
                if self.boat_engine_count:
                    self.boat_vao.render(first=0, vertices=self.boat_engine_count)
                self.boat_vao.render(first=self.plank_offset // 48, vertices=len(self.plank))
            else:
                self.params("mesh", shift=boat)
                self.boat_vao.render()
        self.atlas.texture.use(0)
        self.atlas.normals.use(1)
        self.params(
            "sprite",
            view=matrix.T, time=time, atlas=0, reflect=reflect, relief=1,
            water_y=height, sun=sun, sun_dir=sun_dir, ambient=ambient, clearance=clearance, people=False,
        )
        scene.foliage_vao.render()
        if count:
            self.params("sprite", clearance=(0.0, 0.0, 0.0, 0.0), people=True)
            self.actor_vao.render(vertices=count)
        self.ctx.flush()

    def draw_board(self, game):
        data = np.zeros((7, 9, 4), dtype=np.uint8)
        if game.battle:
            battle = game.battle
            x, z = battle.origin
            moves, scope, area = game.highlights()
            telegraphs = battle.all_telegraphs()
            for p in battle.cells:
                height = game.world.cell(*p).y
                danger = 126 if p in telegraphs else 202 if p in battle.burns else 0
                if p == game.cursor and not game.busy:
                    danger = 255 if not danger else danger
                route = moves.get(game.cursor, (0, ()))[1]
                data[p[1] - z, p[0] - x] = (
                    255 if p in route else 120 if p in moves else 0,
                    251 if p in area else 120 if p in scope else 0,
                    danger,
                    max(0, min(255, round((height + 1) * 255 / 4))),
                )
            origin = float(x), float(z)
        else:
            origin = -500.0, -500.0
        self.board.write(data.tobytes())
        return origin

    def regular_lights(self, game, static):
        effect = game.effects.lighting(game.time)
        if game.battle:
            for u in game.battle.units:
                if u.kind == "boss" and u.hp and u.hp <= u.profile.hp / 2:
                    point = game.visual_position(u.key, u.cell)
                    effect.append((point[0], point[1] + 0.5, point[2], 3.9, FIRE, 1.09))
        fx, _, fz = self.camera.focus
        fixtures = [(x, y, z, r, c, power * game.lamp_gain) for x, y, z, r, c, power in static]
        lights = sorted(fixtures + effect, key=lambda l: (l[0] - fx) ** 2 + (l[2] - fz) ** 2)[:24]
        vp = self.camera.vp
        planes = np.array([vp[3] + vp[i] * sign for i in range(3) for sign in (1, -1)])
        lengths = np.linalg.norm(planes[:, :3], axis=1)
        lights = [l for l in lights if np.all(planes[:, :3] @ l[:3] + planes[:, 3] >= -l[3] * lengths)]
        coords, radiance = np.zeros((24, 4), dtype="f4"), np.zeros((24, 4), dtype="f4")
        for i, (x, y, z, rgb_radius, color, strength) in enumerate(lights):
            coords[i] = (x, y, z, rgb_radius)
            intensity = 0.91 + 0.09 * sin(game.time * 6.0 + x * 1.1 + z)
            radiance[i] = (*color, strength * intensity)
        return len(lights), coords, radiance

    def bin_lights(self, points):
        tiles = np.zeros((14, 24), dtype="u4")
        if len(points) > 0:
            corners = points[:, None, :3] + self.box_signs * points[:, None, 3:4]
            clip = corners @ self.camera.vp[:, :3].T + self.camera.vp[:, 3]
            safe = clip[:, :, 3].min(axis=1) > 0.001
            ndc = clip[:, :, :2] / np.maximum(0.001, clip[:, :, 3:4])
            lo = np.clip(np.floor((ndc.min(axis=1) * 0.5 + 0.5) * (24, 14)), 0, (23, 13)).astype(int)
            hi = np.clip(np.floor((ndc.max(axis=1) * 0.5 + 0.5) * (24, 14)), 0, (23, 13)).astype(int)
            for i in range(len(points)):
                if safe[i]:
                    x, y = lo[i]
                    xx, yy = hi[i]
                    tiles[y : yy + 1, x : xx + 1] |= np.uint32(1 << i)
                else:
                    tiles |= np.uint32(1 << i)
        self.light_tiles.write(tiles.tobytes())
        self.light_tiles.use(11)

    def light_pass(self, game, scene, colors, actors, vertex_count):
        count, points, rad = self.regular_lights(game, scene.lights)
        ids = (
            self.point_shadows.update(self, game, scene, points, rad, count, vertex_count)
            if game.cast_shadows and count > 0
            else (-1,) * 6
        )
        self.bin_lights(points[:count])
        local_params = dict(
            static_shadow=13,
            light_tiles=11,
            points=points,
            radiance=rad,
            local_ids0=ids[:3],
            local_ids1=ids[3:6],
            cast_shadows=game.cast_shadows,
            volume_origin=scene.volume_origin,
            volume_dim=scene.volume_dims,
        )
        self.ctx.disable(gl.DEPTH_TEST | gl.BLEND)
        if game.global_light or game.debug == 5:
            self.volume.update(self, game, scene, colors)
        if game.cast_shadows:
            self.sun_mask_fbo.use()
            self.depth_tex.use(0)
            self.normals.use(1)
            self.shadow_depth.use(2)
            self.params(
                "sun_mask", depth=0, normal=1, shadow=2,
                inverse_view=self.camera.inverse.T, light_matrix=self.light_matrix.T, sun_dir=colors[0],
            )
            self.quads["sun_mask"].render(vertices=3)
        self.sun_mask.use(12)
        self.ao_fbo.use()
        self.depth_tex.use(0)
        self.normals.use(1)
        self.params("occlusion", taps=8 if self.fast else 12, depth=0, normal=1, inverse_view=self.camera.inverse.T)
        self.quads["occlusion"].render(vertices=3)
        self.depth_tex.use(1)
        self.normals.use(2)
        for source, target, axis in ((self.ao, self.ao_tmp_fbo, (1.0, 0.0)), (self.ao_tmp, self.ao_fbo, (0.0, 1.0))):
            target.use()
            source.use(0)
            self.params("ao_blur", ao=0, depth=1, normal=2, axis=axis)
            self.quads["ao_blur"].render(vertices=3)
        self.shafts_fbo.use()
        indoor = getattr(game.world, "indoor", False)
        if not indoor and not game.world.night and game.dusk < 0.96:
            self.depth_tex.use(0)
            self.shadow_depth.use(1)
            self.params(
                "shafts", depth=0, shadow=1, inverse_view=self.camera.inverse.T,
                light_matrix=self.light_matrix.T, eye=tuple(self.camera.eye),
                sun_dir=colors[0], time=game.time, day=game.daylight,
            )
            self.quads["shafts"].render(vertices=3)
        else:
            self.shafts_fbo.clear()
        origin = self.draw_board(game)
        self.lit_fbo.use()
        for i, tex in enumerate((self.albedo, self.normals, self.depth_tex, self.shadow_depth, self.board, self.ao)):
            tex.use(i)
        self.volume.textures[3].use(6)
        self.hills.use(7)
        self.point_shadows.depth.use(8)
        self.point_shadows.static_depth.use(13)
        scene.voxels[0].use(9)
        self.shafts.use(10)
        self.light_tiles.use(11)
        self.sun_mask.use(12)
        sun_dir, sun, ambient, fog = colors
        contacts = np.zeros((24, 4), dtype="f4")
        for i, a in enumerate(actors[:24]):
            lift = max(0.0, a.y - game.world.height(a.x, a.z))
            # Slightly richer grounded contact shadow for the protagonist
            radius_mult = 0.42 if a.frame.startswith("hero_") else 0.35
            contacts[i] = (a.x, a.y, a.z, a.size * radius_mult / (1.0 + 1.8 * lift))
        self.params(
            "light",
            sun_mask=12, color=0, normal=1, depth=2, shadow=3, board=4, occlusion=5, board_origin=origin,
            volume=6, hills=7, point_shadow=8, surface=9, shafts=10, indirect=game.global_light,
            focus_distance=float(np.linalg.norm(self.camera.eye - self.camera.focus)),
            inverse_view=self.camera.inverse.T, light_matrix=self.light_matrix.T,
            eye=tuple(self.camera.eye), sun_dir=sun_dir, sun=sun, ambient=ambient, fog=fog,
            dusk=game.dusk, night=(game.dusk if game.index == 3 else float(game.world.night)),
            indoor=indoor, time=game.time, day=game.daylight, mode=game.debug, **local_params,
            contact_count=min(24, len(actors)), contacts=contacts,
        )
        self.quads["light"].render(vertices=3)
        self.ctx.flush()
        return local_params

    def water_pass(self, game, colors, local_params):
        self.hdr_fbo.use()
        _, _sun, _, fog = colors
        self.lit.use(0)
        self.depth_tex.use(1)
        self.mirror.use(2)
        self.waterbed.use(3)
        self.shadow_depth.use(4)
        self.hills.use(5)
        self.point_shadows.depth.use(8)
        self.point_shadows.static_depth.use(13)
        self.maps[game.index].voxels[0].use(9)
        self.light_tiles.use(11)
        wake = (0.0, 0.0, 0.0, 1.0)
        course = (1.0, 0.0)
        if game.index == 3 and game.state == "crossing" and 0.0 < game.sailing_progress() < 1.0:
            x, _, z = game.boat_position()
            t = game.sailing_progress()
            wake = (x, z, sin(t * 3.14159), -1.0 if game.north_bank else 1.0)
            ahead = ferry_position(min(1.0, t + 0.002))
            behind = ferry_position(max(0.0, t - 0.002))
            course = (ahead[0] - behind[0], ahead[1] - behind[1])
        rings = np.zeros((8, 4), dtype="f4")
        events = game.effects.ripples[-8:]
        for i, (x, y, z, when) in enumerate(events):
            rings[i] = (x, y, z, (game.time - when) / 1.15)
        self.params(
            "water",
            ripples=rings, ripple_count=len(events), cliff_pool=game.world.night,
            scene=0, depth=1, mirror=2, bed=3, shadow=4, hills=5, point_shadow=8, surface=9,
            **local_params, light_matrix=self.light_matrix.T, inverse_view=self.camera.inverse.T,
            wake=wake, course=course, eye=tuple(self.camera.eye), sun_vector=colors[0],
            regional=game.index == 5, fog=fog, pool=(float(game.world.width), float(game.world.depth)),
            water_y=game.world.water_y, time=game.time, day=game.daylight,
            night=(1.0 - game.daylight if game.index == 3 else float(game.world.night)),
            dusk=game.dusk, water_on=game.debug == 0 and not getattr(game.world, "indoor", False),
            drizzle=float(game.index == 2 and not game.reduced),
        )
        self.quads["water"].render(vertices=3)

    def forward_pass(self, game, scene):
        if game.debug:
            return
        art = Art(self.atlas.frames, self.camera)
        danger = [xyz(game.world, p) for p in game.battle.burns] if game.battle else []
        art.ambient(game.world, game.time, scene.lights, self.camera.focus, game.reduced, game.marker(), danger, game.lamp_gain, self.fast)
        environment_counts = (len(art.light), len(art.opaque))
        if not game.reduced:
            for pose, when in game.effects.ghosts:
                _, _, _, _, w, h, pivot = self.atlas.frames[pose.frame]
                scale = pose.size / 80.0
                center = np.array((pose.x + ((w * 0.5 - pivot) * scale) * (-1 if pose.flip else 1), pose.y + h * scale * 0.5, pose.z))
                art.billboard(
                    center, (-1 if pose.flip else 1) * w * scale, h * scale,
                    (0.45, 1.25, 1.38), 0.52 * max(0.0, 1.0 - (game.time - when) / 0.24), 5, pose.frame,
                )
            art.render_step_particles(game.effects.steps, game.time)
        art.render_bursts(game.effects.bursts, game.time, game.reduced)
        self.fx_fbo.use()
        self.fx_fbo.depth_mask = False
        self.ctx.enable_only(gl.BLEND | gl.DEPTH_TEST)
        self.atlas.texture.use(0)
        self.params("fx", view=self.camera.vp.T, vfx=0, focus_only=False, time=game.time)
        additive = len(art.light) // 10
        transparent = len(art.opaque) // 10
        batch = np.asarray(art.light + art.opaque, dtype="f4")
        if batch.size:
            if batch.nbytes > self.fx_buffer.size:
                self.fx_buffer.orphan(batch.nbytes)
            else:
                self.fx_buffer.orphan(self.fx_buffer.size)
            self.fx_buffer.write(batch)
        for first, count, blend in ((0, additive, ADDITIVE), (additive, transparent, ALPHA)):
            if count:
                self.ctx.blend_func = blend
                self.fx_vao.render(first=first, vertices=count)
        if game.index == 2 and not game.reduced:
            self.ctx.blend_func = ALPHA
            self.params("rain", view=self.camera.vp.T, time=game.time, focus=tuple(self.camera.focus))
            self.quads["rain"].render(mode=gl.LINES, vertices=840)
        self.fx_fbo.depth_mask = True
        self.fx_fbo.color_mask = (False, False, False, False)
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.params("fx", focus_only=True)
        for first, count in zip((0, additive), environment_counts):
            if count:
                self.fx_vao.render(first=first, vertices=count // 10)
        self.fx_fbo.color_mask = (True, True, True, True)
        self.ctx.disable(gl.BLEND | gl.DEPTH_TEST)

    def post_pass(self, game):
        self.depth_tex.use(0)
        self.coc_fbo.use()
        self.params("dof_coc", depth=0, inverse_view=self.camera.inverse.T, eye=tuple(self.camera.eye), focus=tuple(self.camera.focus))
        self.quads["dof_coc"].render(vertices=3)
        self.blur_fbo.use()
        self.hdr.use(0)
        self.coc.use(1)
        self.params("dof_bokeh", scene=0, coc=1, taps=8 if self.fast else 16)
        self.quads["dof_bokeh"].render(vertices=3)
        previous = self.hdr
        for i, (tex, fbo) in enumerate(self.bloom_levels):
            fbo.use()
            previous.use(0)
            self.params("bloom", img=0, extract=i == 0, up=False, weight=1.0)
            self.quads["bloom"].render(vertices=3)
            previous = tex
        weights = (0.18, 0.24, 0.26, 0.20, 0.12)
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func = (gl.ONE, gl.ONE)
        for i in range(4, 0, -1):
            self.bloom_levels[i - 1][1].use()
            self.bloom_levels[i][0].use(0)
            self.params("bloom", img=0, extract=False, up=True, weight=weights[i] / weights[i - 1])
            self.quads["bloom"].render(vertices=3)
        self.ctx.disable(gl.BLEND)
        self.output_fbo.use()
        for unit_idx, tex in enumerate((
            self.hdr, self.bloom_levels[0][0], self.depth_tex, self.far_blur,
            self.near_blur, self.normals, *self.grades[game.index],
        )):
            tex.use(unit_idx)
        self.params(
            "post",
            scene=0, bloom=1, depth=2, far=3, near=4, normals=5, grade=6, night_grade=7,
            dusk=game.dusk, inverse_view=self.camera.inverse.T, eye=tuple(self.camera.eye),
            focus=tuple(self.camera.focus), dim=game.effects.screen_dim,
            shock=game.effects.shock(self.camera, game.time, game.reduced),
            motion=float(not game.reduced), mode=game.debug,
        )
        self.quads["post"].render(vertices=3)
        self.ctx.flush()

    def place_boarding_plank(self, extension, boat_y):
        north = extension < 0.0
        reach = abs(apron_tip(north) - (FERRY_NORTH if north else FERRY_SOUTH)[1])
        plank = self.plank.copy()
        outer = plank[:, 2] * np.sign(extension) / PLANK_LENGTH + 0.5
        plank[:, 2] += extension * (reach - PLANK_LENGTH * 0.5)
        plank[:, 1] += PLANK_DECK_Y + abs(extension) * outer * (PLANK_TIP_Y - boat_y - PLANK_DECK_Y)
        self.boat.write(plank.tobytes(), offset=self.plank_offset)

    def render(self, game):
        self.ctx.reset_stats()
        if self.fast != game.fast_quality:
            self.set_quality(game.fast_quality)
        scene = self.scene(game.world)
        colors = self.colors(game)
        wind = (0.91, 0.415) if game.index in (0, 3) else (-0.62, 0.785)
        for program in ("mesh", "shadow", "sprite", "shadow_sprite"):
            self.params(program, time=game.time, wind_dir=wind, wind_strength=0.12 if game.reduced else 1.0)
        bell_age = game.time - game.bell_rang
        pulse = sin(bell_age * 19.0) * exp(-2.8 * bell_age) if game.index == 0 and 0.0 <= bell_age < 2.0 else 0.0
        for program in ("mesh", "shadow"):
            self.params(program, bell=pulse)
        sun_anchor = getattr(game.world, "anchors", {}).get("sun_opening", (29.0, 26.0))
        for name in ("light", "water", "shafts", "inject"):
            self.programs[name].set_uniform("u_quay", game.index == 3)
            self.programs[name].set_uniform("u_sun_anchor", sun_anchor)
        actors = game.actors()
        boat = game.boat_position() if game.index == 3 else None
        if boat is not None:
            self.place_boarding_plank(game.boarding_plank(), boat[1])
        count = self.to_actor_buffer(actors)
        self.shadow_pass(game, scene, count, unit(np.array(colors[0])))
        hero = next((a for a in actors if a.frame.startswith("hero_")), None)
        if game.debug == 0 and not getattr(game.world, "indoor", False):
            self.geometry_pass(scene, count, game.time, colors, True, game.world.water_y, boat, hero)
        self.geometry_pass(scene, count, game.time, colors, False, game.world.water_y, boat, hero)
        local_params = self.light_pass(game, scene, colors, actors, count)
        self.water_pass(game, colors, local_params)
        self.forward_pass(game, scene)
        self.post_pass(game)
        self.last_stats = {
            "draw_calls": self.ctx.draw_calls,
            "program_binds": self.ctx.program_binds,
            "fbo_binds": self.ctx.fbo_binds,
            "scene_tris": scene.triangle_count,
            "actors": len(actors),
            "internal_res": f"{self.size[0]}x{self.size[1]}",
            "gl_version": self.ctx.info["GL_VERSION"],
            "gl_renderer": self.ctx.info["GL_RENDERER"],
            "pass_name": DEBUG_PASS_NAMES.get(game.debug, "Custom"),
        }
        game.render_stats = self.last_stats

    def present(self, surface):
        native = (
            surface.get_masks() == (0xFF0000, 0xFF00, 0xFF, 0xFF000000)
            and surface.get_pitch() == surface.get_width() * 4
        )
        pixels = np.frombuffer(surface.get_view("1"), dtype=np.uint8) if native else pg.image.tobytes(surface, "RGBA", True)
        self.ui_tex.write(pixels)
        self.output_fbo.use()
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func = ALPHA
        self.ui_tex.use(0)
        self.params("ui", ui=0, bgra=native)
        self.quads["ui"].render(vertices=3)
        self.ctx.disable(gl.BLEND)
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, *self.drawable)
        self.ctx.screen.clear(0.012, 0.019, 0.023, 1.0)
        self.ctx.viewport = self.fb_viewport
        self.output.use(0)
        self.params("ui", bgra=False)
        self.quads["ui"].render(vertices=3)

    def capture(self, path):
        data = self.output_fbo.read(components=3, alignment=1)
        im = Image.frombytes("RGB", self.size, data).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)

    def release(self):
        for batch in getattr(self, "boat_pbr_batches", ()):
            batch.release()
        self.boat_pbr_batches = []
        for gpu_world in self.maps.values():
            gpu_world.release()
        self.maps.clear()
        self.volume.release()
        self.point_shadows.release()
        self.atlas.release()
        for tex in (
            self.materials, self.garden, self.craft, self.painted, self.altar, self.waterbed,
            self.hills, self.light_tiles, self.board, self.white_1x1, self.ui_tex, self.shadow_depth,
            self.albedo, self.normals, self.depth_tex, self.lit, self.hdr, self.sun_mask,
            self.ao, self.shafts, self.mirror, self.mirror_depth, self.ao_tmp, self.coc,
            self.far_blur, self.near_blur, self.output,
        ):
            tex.release()
        for pair in self.grades:
            for tex in pair:
                tex.release()
        for tex, fbo in self.bloom_levels:
            fbo.release()
            tex.release()
        for fbo in (
            self.shadow_fbo, self.gbuffer, self.lit_fbo, self.hdr_fbo, self.fx_fbo,
            self.sun_mask_fbo, self.ao_fbo, self.shafts_fbo, self.mirror_fbo,
            self.ao_tmp_fbo, self.coc_fbo, self.blur_fbo, self.output_fbo,
        ):
            fbo.release()
        for vao in (
            *self.quads.values(), self.boat_vao, self.boat_shadow,
            self.actor_vao, self.actor_shadow, self.fx_vao,
        ):
            vao.release()
        for buf in (self.boat, self.dynamic, self.fx_buffer):
            buf.release()
        for prog in self.programs.values():
            prog.release()
