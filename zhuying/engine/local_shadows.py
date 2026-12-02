"""Six depth views per nearby light, packed into one native OpenGL 4.1 depth atlas."""
import numpy as np

from zhuying.engine import gl_native as gl

SLOTS = 6
FACE_SIZE = 256
NEAR = 0.32
# Rows are camera right, up, and backward. The lookup in light.frag uses the same order.
BASES = np.array([
    ((0, 0, -1), (0, -1, 0), (-1, 0, 0)),
    ((0, 0, 1), (0, -1, 0), (1, 0, 0)),
    ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
], dtype="f4")


def triangle_bounds(vertices, stride):
    points = vertices.reshape(-1, 3, stride)[:, :, :3]
    return points.min(axis=1), points.max(axis=1)


class CasterSubset:
    def __init__(self, ctx, program, binding, bounds, mask=None):
        self.mask = mask
        self.bounds = bounds
        self.indices = ctx.buffer(reserve=4, dynamic=True)
        self.vao = ctx.vertex_array(program, [binding], index_buffer=self.indices)
        self.cache = {}
        self.count = 0

    def select(self, center, radius):
        key = (*center, radius)
        ids = self.cache.get(key)
        if ids is None:
            low, high = self.bounds
            left = center - radius
            right = center + radius
            inside = (high[:, 0] >= left[0]) & (low[:, 0] <= right[0]) & (high[:, 2] >= left[2]) & (low[:, 2] <= right[2])
            inside &= (high[:, 1] >= left[1]) & (low[:, 1] <= right[1])
            if self.mask is not None:
                inside &= self.mask
            triangles = np.flatnonzero(inside).astype("u4")
            ids = (3 * triangles[:, None] + np.arange(3, dtype="u4")).ravel()
            if len(self.cache) >= 24:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = ids
        self.count = ids.size
        if self.count:
            self.indices.orphan(ids.nbytes)
            self.indices.write(ids)

    def draw(self):
        if self.count:
            self.vao.render(vertices=self.count)

    def release(self):
        self.vao.release()
        self.indices.release()


class PointShadows:
    def __init__(self, renderer):
        self.depth = renderer.depth((6 * FACE_SIZE, SLOTS * FACE_SIZE))
        self.fbo = renderer.ctx.framebuffer(depth_attachment=self.depth)
        self.static_depth = renderer.depth(self.depth.size)
        self.static_fbo = renderer.ctx.framebuffer(depth_attachment=self.static_depth)
        self.cached = [None] * SLOTS
        self.scene = None
        self.subsets = []
        self.regions = [None] * SLOTS
        self.previous = None
        self.time = -1.0

    def update(self, r, game, scene, points, energy, count, actors):
        if scene is not self.scene:
            self._release_subsets()
            for _ in range(SLOTS):
                binding = (scene.mesh, "3f 12x 2f 12x 1f", "in_pos", "in_uv", "in_material")
                mesh = CasterSubset(r.ctx, r.programs["shadow"], binding, scene.mesh_bounds, ~scene.flexible_mesh)
                fabric = CasterSubset(r.ctx, r.programs["shadow"], binding, scene.mesh_bounds, scene.flexible_mesh)
                leaves = CasterSubset(
                    r.ctx,
                    r.programs["shadow_sprite"],
                    (scene.foliage, "3f 2f 4f 2f", "in_pos", "in_uv", "in_tint", "in_wind"),
                    scene.foliage_bounds,
                )
                self.subsets.append((mesh, fabric, leaves))
            self.cached = [None] * SLOTS
            self.scene, self.regions, self.previous = scene, [None] * SLOTS, None
        dist2 = ((points[:count, :3] - r.camera.focus) ** 2).sum(axis=1)
        score = energy[:count, :3].max(axis=1) * energy[:count, 3] * points[:count, 3] ** 2 / (1.0 + dist2)
        selected = np.argsort(-score, kind="stable")[:SLOTS]
        ids = tuple(map(int, selected)) + (-1,) * (SLOTS - len(selected))
        signature = points[selected].tobytes()
        if self.previous == signature and 0 <= game.time - self.time < 1 / 30:
            return ids
        self.previous, self.time = signature, game.time
        self.fbo.use()
        self.fbo.clear(depth=1.0)
        r.ctx.enable_only(gl.DEPTH_TEST)
        r.atlas.texture.use(0)
        r.params("shadow_sprite", time=game.time, atlas=0)
        for slot, index in enumerate(selected):
            position = points[index, :3]
            far = max(NEAR + 0.1, float(points[index, 3]))
            center = np.floor(position / 2.0) * 2.0 + 1.0
            region = (*center, int(np.ceil(far)))
            mesh, fabric, leaves = self.subsets[slot]
            if region != self.regions[slot]:
                for subset in (mesh, fabric, leaves):
                    subset.select(center, region[-1] + 1.4)
                self.regions[slot] = region
            projection = np.eye(4, dtype="f4")
            projection[2:, 2:] = ((-(far + NEAR) / (far - NEAR), -2 * far * NEAR / (far - NEAR)), (-1.0, 0.0))
            source = points[index].tobytes()
            refresh = source != self.cached[slot]
            if refresh:
                self.static_fbo.use()
                self.static_fbo.clear(depth=1.0, viewport=(0, slot * FACE_SIZE, 6 * FACE_SIZE, FACE_SIZE))
                self.cached[slot] = source
            for face, basis in enumerate(BASES):
                view = np.eye(4, dtype="f4")
                view[:3, :3], view[:3, 3] = basis, -basis @ position
                matrix = projection @ view
                viewport = (face * FACE_SIZE, slot * FACE_SIZE, FACE_SIZE, FACE_SIZE)
                r.params("shadow", view=matrix.T, shift=(0.0, 0.0, 0.0))
                if refresh:
                    self.static_fbo.use()
                    r.ctx.viewport = viewport
                    mesh.draw()
                self.fbo.use()
                r.ctx.viewport = viewport
                fabric.draw()
                if game.index == 3:
                    r.params("shadow", shift=game.boat_position())
                    r.boat_shadow.render()
                r.params("shadow_sprite", view=matrix.T)
                leaves.draw()
                if actors:
                    r.actor_shadow.render(vertices=actors)
        return ids

    def _release_subsets(self):
        for pair in self.subsets:
            for subset in pair:
                subset.release()
        self.subsets = []

    def release(self):
        self._release_subsets()
        self.fbo.release()
        self.depth.release()
        self.static_fbo.release()
        self.static_depth.release()
