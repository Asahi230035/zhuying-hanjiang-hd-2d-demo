"""Map-space diffuse irradiance, injected and propagated on the GPU in native OpenGL 4.1."""
import numpy as np

from zhuying.engine import gl_native as gl

DEFAULT_DIMS = (100, 16, 62)
DEFAULT_ORIGIN = (-2.0, -3.0, -2.0)


def volume_bounds(world):
    """Compute a tight per-map 1-metre voxel grid enclosing all expanded and indoor worlds."""
    nx = max(32, min(144, int(world.width) + 6))
    nz = max(24, min(88, int(world.depth) + 6))
    ny = 12 if getattr(world, "indoor", False) else 16
    return (nx, ny, nz), (-2.0, -3.0, -2.0)


def voxel_materials(ctx, vertices, plants, atlas, material_colors, dims=DEFAULT_DIMS, origin=DEFAULT_ORIGIN):
    """Rasterize mesh samples and alpha-tested scenery into one-metre surface cells."""
    nx, ny, nz = dims
    color = np.zeros((nz, ny, nx, 3), dtype="f4")
    normal = np.zeros_like(color)
    weights = np.zeros((nz, ny, nx), dtype="f4")

    def deposit(p, rgb, n):
        ix, iy, iz = np.floor(p - origin).astype("i4").T
        keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        indices = iz[keep], iy[keep], ix[keep]
        np.add.at(color, indices, rgb[keep])
        np.add.at(normal, indices, n[keep])
        np.add.at(weights, indices, 1.0)

    triangles = vertices.reshape(-1, 3, 12)
    points = triangles[:, :, :3]
    edges = np.linalg.norm(points - np.roll(points, 1, axis=1), axis=2).max(axis=1)
    levels = np.clip(np.ceil(edges / 1.05), 1, 18).astype(int)
    for level in np.unique(levels):
        batch = triangles[levels == level]
        a, b, c = batch[:, :, :3].transpose(1, 0, 2)
        mats = np.minimum(batch[:, 0, 11].astype(int), len(material_colors) - 1)
        rgb = np.clip(batch[:, 0, 8:11] * material_colors[mats], 0, 1)
        n = batch[:, 0, 3:6]
        for i in range(level + 1):
            for j in range(level + 1 - i):
                deposit(a + (b - a) * (i / level) + (c - a) * (j / level), rgb, n)
    for kind, x, y, z, size, _yaw in plants:
        sample = atlas.voxel_samples.get(kind + "_plant")
        if sample is None:
            continue
        offsets, rgb = sample
        p = offsets * size + (x, y, z)
        deposit(p, rgb, np.broadcast_to((0.0, 0.55, 0.84), p.shape))
    w = np.maximum(weights[..., None], 1.0)
    rgb = np.clip(color / w, 0.0, 1.0)
    n = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 0.001)
    occupancy = (weights[..., None] > 0).astype("f4")
    fields = []
    for field in (np.concatenate((rgb, occupancy), axis=-1), n * 0.5 + 0.5):
        texture = ctx.texture3d(dims, field.shape[-1], (field * 255).astype("u1").tobytes(), alignment=1)
        texture.filter = gl.NEAREST, gl.NEAREST
        texture.set_wrap(False, False, False)
        fields.append(texture)
    fields[0].filter = gl.LINEAR, gl.LINEAR
    return fields


class DiffuseVolume:
    def __init__(self, ctx, dims=DEFAULT_DIMS):
        self.ctx = ctx
        self.dims = None
        self.textures = []
        self.targets = []
        self._allocate(dims)
        self.map_index = None
        self.updated = -2.0
        self.pass_index = 5

    def _allocate(self, dims):
        if dims == self.dims:
            return
        self.release()
        nx, ny, nz = dims
        self.dims = dims
        self.textures = [self.ctx.texture((nx * ny, nz), 4, dtype="f2") for _ in range(4)]
        for tex in self.textures:
            tex.filter = gl.LINEAR, gl.LINEAR
            tex.set_wrap(False, False)
        self.targets = [self.ctx.framebuffer((tex,)) for tex in self.textures]

    def update(self, renderer, game, scene, colors):
        if scene.volume_dims != self.dims:
            self._allocate(scene.volume_dims)
            self.map_index = None
        new_map = self.map_index != game.index or game.time < self.updated
        if new_map or (self.pass_index == 5 and game.time - self.updated >= 0.075):
            self.map_index, self.updated = game.index, game.time
            self.inject(renderer, game, scene, colors)
            self.pass_index = 0
        steps = 5 if new_map else 2
        for i in range(self.pass_index, min(5, self.pass_index + steps)):
            prev = 0 if i == 0 else 1 + (i - 1) % 2
            dest = 3 if i == 4 else 1 + i % 2
            self.textures[0].use(0)
            self.textures[prev].use(1)
            scene.voxels[0].use(2)
            scene.voxels[1].use(3)
            self.targets[dest].use()
            renderer.params("propagate", emission=0, previous=1, surface=2, normals=3, gather=i == 4)
            renderer.quads["propagate"].render(vertices=3)
            self.pass_index = i + 1

    def inject(self, renderer, game, scene, colors):
        self.targets[0].use()
        scene.voxels[0].use(0)
        scene.voxels[1].use(1)
        sun_dir, sun, ambient, _ = colors
        lights = [(x, y, z, r, c, p * game.lamp_gain) for x, y, z, r, c, p in scene.lights]
        lights = game.effects.lighting(game.time) + lights
        pos = np.zeros((64, 4), dtype="f4")
        energy = np.zeros_like(pos)
        for i, (x, y, z, r, c, strength) in enumerate(lights[:64]):
            pos[i] = (x, y, z, r)
            energy[i] = (*c, strength)
        renderer.params(
            "inject",
            surface=0,
            normals=1,
            origin=scene.volume_origin,
            sun_dir=sun_dir,
            sun=sun,
            ambient=ambient,
            time=game.time,
            day=game.daylight,
            count=min(len(lights), 64),
            points=pos,
            energy=energy,
        )
        renderer.quads["inject"].render(vertices=3)

    def release(self):
        for fbo in self.targets:
            fbo.release()
        for tex in self.textures:
            tex.release()
        self.targets = []
        self.textures = []
        self.dims = None
