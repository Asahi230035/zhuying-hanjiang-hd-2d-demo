"""Thin, high-performance native OpenGL 4.1 Core backend built on PyOpenGL.

Replaces ModernGL with direct OpenGL 4.1 Core calls while providing:
- Safe shader compilation with line-numbered error diagnostics
- Uniform location & scalar caching to cut redundant driver calls
- Explicit resource lifecycle management (glDelete*)
- Per-frame draw call and state-change counters for the F3 inspector HUD
"""
import ctypes
import re

import numpy as np
import OpenGL

# Disable per-call Python error-checking overhead by default; re-enable via --gl-debug.
OpenGL.ERROR_CHECKING = False
OpenGL.ERROR_LOGGING = False

from OpenGL import GL as gl  # noqa: E402

try:
    from OpenGL.GL.EXT.texture_filter_anisotropic import (
        GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT,
        GL_TEXTURE_MAX_ANISOTROPY_EXT,
    )
except ImportError:
    GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF
    GL_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE

# Public OpenGL constants mirrored for concise renderer calls
DEPTH_TEST = 1
BLEND = 2
TRIANGLES = gl.GL_TRIANGLES
LINES = gl.GL_LINES
NEAREST = gl.GL_NEAREST
LINEAR = gl.GL_LINEAR
LINEAR_MIPMAP_LINEAR = gl.GL_LINEAR_MIPMAP_LINEAR
SRC_ALPHA = gl.GL_SRC_ALPHA
ONE_MINUS_SRC_ALPHA = gl.GL_ONE_MINUS_SRC_ALPHA
ONE = gl.GL_ONE
ZERO = gl.GL_ZERO

_FORMAT_TABLE = {
    ("f1", 1): (gl.GL_R8, gl.GL_RED, gl.GL_UNSIGNED_BYTE),
    ("f1", 2): (gl.GL_RG8, gl.GL_RG, gl.GL_UNSIGNED_BYTE),
    ("f1", 3): (gl.GL_RGB8, gl.GL_RGB, gl.GL_UNSIGNED_BYTE),
    ("f1", 4): (gl.GL_RGBA8, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE),
    ("f2", 1): (gl.GL_R16F, gl.GL_RED, gl.GL_FLOAT),
    ("f2", 2): (gl.GL_RG16F, gl.GL_RG, gl.GL_FLOAT),
    ("f2", 3): (gl.GL_RGB16F, gl.GL_RGB, gl.GL_FLOAT),
    ("f2", 4): (gl.GL_RGBA16F, gl.GL_RGBA, gl.GL_FLOAT),
    ("f4", 1): (gl.GL_R32F, gl.GL_RED, gl.GL_FLOAT),
    ("f4", 2): (gl.GL_RG32F, gl.GL_RG, gl.GL_FLOAT),
    ("f4", 3): (gl.GL_RGB32F, gl.GL_RGB, gl.GL_FLOAT),
    ("f4", 4): (gl.GL_RGBA32F, gl.GL_RGBA, gl.GL_FLOAT),
    ("u4", 1): (gl.GL_R32UI, gl.GL_RED_INTEGER, gl.GL_UNSIGNED_INT),
}

_SAMPLER_TYPES = {
    gl.GL_SAMPLER_2D,
    gl.GL_SAMPLER_3D,
    gl.GL_SAMPLER_2D_ARRAY,
    gl.GL_UNSIGNED_INT_SAMPLER_2D,
    gl.GL_INT_SAMPLER_2D,
    gl.GL_SAMPLER_2D_SHADOW,
}

_FMT_TOKEN = re.compile(r"^(\d+)([fxui])$")


class GLError(RuntimeError):
    """Raised on OpenGL shader compilation, linking, or framebuffer errors."""


def _compile_shader(source, shader_type, label):
    shader = gl.glCreateShader(shader_type)
    gl.glShaderSource(shader, source)
    gl.glCompileShader(shader)
    status = gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS)
    if not status:
        log = gl.glGetShaderInfoLog(shader)
        if isinstance(log, bytes):
            log = log.decode("utf-8", errors="replace")
        gl.glDeleteShader(shader)
        raise GLError(f"Shader compile error ({label}):\n{log}")
    return shader


class ShaderProgram:
    """Compiled native OpenGL 4.1 shader program with cached uniform metadata."""

    def __init__(self, ctx, vertex_shader, fragment_shader, name="program"):
        self.ctx = ctx
        self.name = name
        vs = _compile_shader(vertex_shader, gl.GL_VERTEX_SHADER, f"{name}.vert")
        try:
            fs = _compile_shader(fragment_shader, gl.GL_FRAGMENT_SHADER, f"{name}.frag")
        except Exception:
            gl.glDeleteShader(vs)
            raise
        prog = gl.glCreateProgram()
        gl.glAttachShader(prog, vs)
        gl.glAttachShader(prog, fs)
        gl.glLinkProgram(prog)
        gl.glDeleteShader(vs)
        gl.glDeleteShader(fs)
        status = gl.glGetProgramiv(prog, gl.GL_LINK_STATUS)
        if not status:
            log = gl.glGetProgramInfoLog(prog)
            if isinstance(log, bytes):
                log = log.decode("utf-8", errors="replace")
            gl.glDeleteProgram(prog)
            raise GLError(f"Program link error ({name}):\n{log}")
        self.id = int(prog)
        self.uniforms = {}
        self._scalar_cache = {}
        self._introspect_uniforms()

    def _introspect_uniforms(self):
        count = int(gl.glGetProgramiv(self.id, gl.GL_ACTIVE_UNIFORMS))
        for i in range(count):
            raw_name, size, gl_type = gl.glGetActiveUniform(self.id, i)
            if isinstance(raw_name, bytes):
                raw_name = raw_name.decode("utf-8")
            clean_name = raw_name.split("[", 1)[0]
            loc = int(gl.glGetUniformLocation(self.id, raw_name))
            if loc >= 0:
                self.uniforms[clean_name] = (loc, int(gl_type), int(size))

    def use(self):
        if self.ctx._bound_program != self.id:
            gl.glUseProgram(self.id)
            self.ctx._bound_program = self.id
            self.ctx.program_binds += 1

    def set_uniform(self, name, value):
        info = self.uniforms.get(name)
        if info is None:
            return
        self.use()
        loc, gl_type, size = info

        if gl_type == gl.GL_FLOAT_MAT4:
            arr = np.ascontiguousarray(value, dtype=np.float32)
            gl.glUniformMatrix4fv(loc, 1, gl.GL_FALSE, arr)
            return

        if size > 1:
            arr = np.ascontiguousarray(value, dtype=np.float32)
            if gl_type == gl.GL_FLOAT_VEC4:
                gl.glUniform4fv(loc, min(size, arr.size // 4), arr)
            elif gl_type == gl.GL_FLOAT_VEC3:
                gl.glUniform3fv(loc, min(size, arr.size // 3), arr)
            elif gl_type == gl.GL_FLOAT_VEC2:
                gl.glUniform2fv(loc, min(size, arr.size // 2), arr)
            elif gl_type == gl.GL_FLOAT:
                gl.glUniform1fv(loc, min(size, arr.size), arr)
            return

        if gl_type in _SAMPLER_TYPES or gl_type in (gl.GL_INT, gl.GL_BOOL):
            iv = int(value)
            if self._scalar_cache.get(loc) != iv:
                gl.glUniform1i(loc, iv)
                self._scalar_cache[loc] = iv
            return

        if gl_type == gl.GL_FLOAT:
            fv = float(value)
            if self._scalar_cache.get(loc) != fv:
                gl.glUniform1f(loc, fv)
                self._scalar_cache[loc] = fv
            return

        if gl_type == gl.GL_FLOAT_VEC2:
            v = (float(value[0]), float(value[1]))
            if self._scalar_cache.get(loc) != v:
                gl.glUniform2f(loc, v[0], v[1])
                self._scalar_cache[loc] = v
            return

        if gl_type == gl.GL_FLOAT_VEC3:
            v = (float(value[0]), float(value[1]), float(value[2]))
            if self._scalar_cache.get(loc) != v:
                gl.glUniform3f(loc, v[0], v[1], v[2])
                self._scalar_cache[loc] = v
            return

        if gl_type == gl.GL_FLOAT_VEC4:
            v = (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
            if self._scalar_cache.get(loc) != v:
                gl.glUniform4f(loc, v[0], v[1], v[2], v[3])
                self._scalar_cache[loc] = v
            return

        if gl_type == gl.GL_INT_VEC3:
            v = (int(value[0]), int(value[1]), int(value[2]))
            if self._scalar_cache.get(loc) != v:
                gl.glUniform3i(loc, v[0], v[1], v[2])
                self._scalar_cache[loc] = v
            return

        if gl_type == gl.GL_INT_VEC2:
            v = (int(value[0]), int(value[1]))
            if self._scalar_cache.get(loc) != v:
                gl.glUniform2i(loc, v[0], v[1])
                self._scalar_cache[loc] = v
            return

    def release(self):
        if self.id:
            if self.ctx._bound_program == self.id:
                gl.glUseProgram(0)
                self.ctx._bound_program = 0
            gl.glDeleteProgram(self.id)
            self.id = 0


class Buffer:
    """Native OpenGL vertex or index buffer object."""

    def __init__(self, ctx, data=None, reserve=0, dynamic=False):
        self.ctx = ctx
        self.id = int(gl.glGenBuffers(1))
        self.usage = gl.GL_DYNAMIC_DRAW if dynamic else gl.GL_STATIC_DRAW
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.id)
        if data is not None:
            raw = memoryview(data) if not isinstance(data, (bytes, bytearray, np.ndarray)) else data
            self.size = raw.nbytes if hasattr(raw, "nbytes") else len(raw)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, self.size, raw, self.usage)
        else:
            self.size = max(4, int(reserve))
            gl.glBufferData(gl.GL_ARRAY_BUFFER, self.size, None, self.usage)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def orphan(self, size=-1):
        new_size = self.size if size < 0 else max(4, int(size))
        self.size = new_size
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.id)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, new_size, None, self.usage)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def write(self, data, offset=0):
        nbytes = data.nbytes if hasattr(data, "nbytes") else len(data)
        if nbytes == 0:
            return
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.id)
        if offset == 0 and nbytes > self.size:
            self.size = nbytes
            gl.glBufferData(gl.GL_ARRAY_BUFFER, nbytes, data, self.usage)
        else:
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, int(offset), nbytes, data)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def read(self):
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.id)
        data = gl.glGetBufferSubData(gl.GL_ARRAY_BUFFER, 0, self.size)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        return bytes(data)

    def release(self):
        if self.id:
            gl.glDeleteBuffers(1, [self.id])
            self.id = 0


class VertexArray:
    """Native OpenGL 4.1 Vertex Array Object (VAO)."""

    def __init__(self, ctx, program, content=(), index_buffer=None):
        self.ctx = ctx
        self.program = program
        self.id = int(gl.glGenVertexArrays(1))
        self.index_buffer = index_buffer
        self.vertex_count = 0

        gl.glBindVertexArray(self.id)
        for item in content:
            buf, fmt, *names = item
            tokens = fmt.split()
            stride = 0
            layout = []
            name_idx = 0
            for tok in tokens:
                m = _FMT_TOKEN.match(tok)
                if not m:
                    raise GLError(f"Unsupported vertex format token: {tok!r}")
                count = int(m.group(1))
                kind = m.group(2)
                if kind == "x":
                    stride += count
                elif kind == "f":
                    layout.append((names[name_idx], count, gl.GL_FLOAT, stride))
                    stride += count * 4
                    name_idx += 1
                else:
                    raise GLError(f"Unsupported vertex component kind: {kind!r}")
            if stride > 0 and self.vertex_count == 0:
                self.vertex_count = buf.size // stride
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, buf.id)
            for attr_name, comp_count, gl_type, byte_offset in layout:
                loc = int(gl.glGetAttribLocation(program.id, attr_name))
                if loc >= 0:
                    gl.glEnableVertexAttribArray(loc)
                    gl.glVertexAttribPointer(
                        loc, comp_count, gl_type, gl.GL_FALSE, stride, ctypes.c_void_p(byte_offset)
                    )
        if index_buffer is not None:
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, index_buffer.id)
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def render(self, mode=TRIANGLES, vertices=-1, first=0):
        self.program.use()
        gl.glBindVertexArray(self.id)
        if self.index_buffer is not None:
            count = self.index_buffer.size // 4 if vertices < 0 else int(vertices)
            if count > 0:
                gl.glDrawElements(mode, count, gl.GL_UNSIGNED_INT, ctypes.c_void_p(int(first) * 4))
                self.ctx.draw_calls += 1
        else:
            count = self.vertex_count if vertices < 0 else int(vertices)
            if count > 0:
                gl.glDrawArrays(mode, int(first), count)
                self.ctx.draw_calls += 1

    def release(self):
        if self.id:
            gl.glDeleteVertexArrays(1, [self.id])
            self.id = 0


class Texture:
    """Native OpenGL texture supporting 2D, 2D Array, 3D, and Depth targets."""

    def __init__(self, ctx, target, size, components=4, data=None, dtype="f1", depth=False, alignment=1):
        self.ctx = ctx
        self.target = target
        self.size = tuple(size)
        self.components = components
        self.dtype = dtype
        self.depth = depth
        self.alignment = alignment
        self.id = int(gl.glGenTextures(1))

        if depth:
            self.internal_fmt = gl.GL_DEPTH_COMPONENT24
            self.pixel_fmt = gl.GL_DEPTH_COMPONENT
            self.pixel_type = gl.GL_FLOAT
        else:
            self.internal_fmt, self.pixel_fmt, self.pixel_type = _FORMAT_TABLE[(dtype, components)]

        self._bind_scratch()
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, alignment)

        if target == gl.GL_TEXTURE_2D:
            w, h = self.size
            gl.glTexImage2D(target, 0, self.internal_fmt, w, h, 0, self.pixel_fmt, self.pixel_type, data)
        elif target == gl.GL_TEXTURE_2D_ARRAY:
            w, h, layers = self.size
            gl.glTexImage3D(target, 0, self.internal_fmt, w, h, layers, 0, self.pixel_fmt, self.pixel_type, data)
        elif target == gl.GL_TEXTURE_3D:
            w, h, d = self.size
            gl.glTexImage3D(target, 0, self.internal_fmt, w, h, d, 0, self.pixel_fmt, self.pixel_type, data)

        default_filter = NEAREST if (depth or dtype == "u4") else LINEAR
        gl.glTexParameteri(target, gl.GL_TEXTURE_MIN_FILTER, default_filter)
        gl.glTexParameteri(target, gl.GL_TEXTURE_MAG_FILTER, default_filter)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)
        if target == gl.GL_TEXTURE_3D:
            gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_R, gl.GL_REPEAT)
        if depth:
            gl.glTexParameteri(target, gl.GL_TEXTURE_COMPARE_MODE, gl.GL_NONE)
        gl.glBindTexture(target, 0)

    def _bind_scratch(self):
        gl.glActiveTexture(gl.GL_TEXTURE0 + self.ctx._scratch_tex_unit)
        gl.glBindTexture(self.target, self.id)

    def set_filter(self, min_filter, mag_filter):
        self._bind_scratch()
        gl.glTexParameteri(self.target, gl.GL_TEXTURE_MIN_FILTER, min_filter)
        gl.glTexParameteri(self.target, gl.GL_TEXTURE_MAG_FILTER, mag_filter)

    @property
    def filter(self):
        return None

    @filter.setter
    def filter(self, pair):
        self.set_filter(pair[0], pair[1])

    def set_wrap(self, repeat_x=True, repeat_y=True, repeat_z=True):
        self._bind_scratch()
        gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT if repeat_x else gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT if repeat_y else gl.GL_CLAMP_TO_EDGE)
        if self.target == gl.GL_TEXTURE_3D:
            gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_R, gl.GL_REPEAT if repeat_z else gl.GL_CLAMP_TO_EDGE)

    @property
    def repeat_x(self):
        return True

    @repeat_x.setter
    def repeat_x(self, val):
        self._bind_scratch()
        gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT if val else gl.GL_CLAMP_TO_EDGE)

    @property
    def repeat_y(self):
        return True

    @repeat_y.setter
    def repeat_y(self, val):
        self._bind_scratch()
        gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT if val else gl.GL_CLAMP_TO_EDGE)

    @property
    def repeat_z(self):
        return True

    @repeat_z.setter
    def repeat_z(self, val):
        if self.target == gl.GL_TEXTURE_3D:
            self._bind_scratch()
            gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_R, gl.GL_REPEAT if val else gl.GL_CLAMP_TO_EDGE)

    @property
    def anisotropy(self):
        return 1.0

    @anisotropy.setter
    def anisotropy(self, val):
        self._bind_scratch()
        gl.glTexParameterf(self.target, GL_TEXTURE_MAX_ANISOTROPY_EXT, float(val))

    def build_mipmaps(self):
        self._bind_scratch()
        gl.glGenerateMipmap(self.target)

    def write(self, data, viewport=None):
        self._bind_scratch()
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, self.alignment)
        if self.target == gl.GL_TEXTURE_2D:
            if viewport is None:
                x, y, w, h = 0, 0, self.size[0], self.size[1]
            else:
                x, y, w, h = viewport
            gl.glTexSubImage2D(self.target, 0, x, y, w, h, self.pixel_fmt, self.pixel_type, data)
        elif self.target == gl.GL_TEXTURE_2D_ARRAY:
            x, y, z, w, h, d = viewport if viewport is not None else (0, 0, 0, *self.size)
            gl.glTexSubImage3D(self.target, 0, x, y, z, w, h, d, self.pixel_fmt, self.pixel_type, data)
        elif self.target == gl.GL_TEXTURE_3D:
            x, y, z, w, h, d = viewport if viewport is not None else (0, 0, 0, *self.size)
            gl.glTexSubImage3D(self.target, 0, x, y, z, w, h, d, self.pixel_fmt, self.pixel_type, data)

    def use(self, unit=0):
        gl.glActiveTexture(gl.GL_TEXTURE0 + int(unit))
        gl.glBindTexture(self.target, self.id)

    def read(self):
        self._bind_scratch()
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        data = gl.glGetTexImage(self.target, 0, self.pixel_fmt, self.pixel_type)
        return bytes(data)

    def release(self):
        if self.id:
            gl.glDeleteTextures(1, [self.id])
            self.id = 0


class Framebuffer:
    """Native OpenGL 4.1 Framebuffer Object (FBO) or default window framebuffer."""

    def __init__(self, ctx, color_attachments=(), depth_attachment=None, is_screen=False):
        self.ctx = ctx
        self.is_screen = is_screen
        self.color_attachments = tuple(color_attachments)
        self.depth_attachment = depth_attachment
        self._depth_mask = True
        self._color_mask = (True, True, True, True)

        if is_screen:
            self.id = 0
            self.width, self.height = 0, 0
            return

        self.id = int(gl.glGenFramebuffers(1))
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.id)

        ref = self.color_attachments[0] if self.color_attachments else depth_attachment
        self.width, self.height = ref.size[0], ref.size[1]

        draw_bufs = []
        for i, tex in enumerate(self.color_attachments):
            att = gl.GL_COLOR_ATTACHMENT0 + i
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, att, gl.GL_TEXTURE_2D, tex.id, 0)
            draw_bufs.append(att)

        if draw_bufs:
            gl.glDrawBuffers(len(draw_bufs), draw_bufs)
        else:
            gl.glDrawBuffer(gl.GL_NONE)
            gl.glReadBuffer(gl.GL_NONE)

        if depth_attachment is not None:
            gl.glFramebufferTexture2D(
                gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, depth_attachment.id, 0
            )

        status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        if status != gl.GL_FRAMEBUFFER_COMPLETE:
            gl.glDeleteFramebuffers(1, [self.id])
            raise GLError(f"Incomplete framebuffer: status=0x{int(status):X}")

    def use(self):
        if self.ctx._bound_fbo != self.id:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.id)
            self.ctx._bound_fbo = self.id
            self.ctx.fbo_binds += 1
        if not self.is_screen:
            self.ctx.viewport = (0, 0, self.width, self.height)

    @property
    def depth_mask(self):
        return self._depth_mask

    @depth_mask.setter
    def depth_mask(self, val):
        self._depth_mask = bool(val)
        gl.glDepthMask(gl.GL_TRUE if val else gl.GL_FALSE)

    @property
    def color_mask(self):
        return self._color_mask

    @color_mask.setter
    def color_mask(self, mask):
        self._color_mask = tuple(bool(x) for x in mask)
        gl.glColorMask(*self._color_mask)

    def clear(self, r=0.0, g=0.0, b=0.0, a=0.0, *, depth=1.0, viewport=None):
        self.use()
        mask = 0
        if self.is_screen or self.color_attachments:
            gl.glClearColor(float(r), float(g), float(b), float(a))
            mask |= gl.GL_COLOR_BUFFER_BIT
        if self.is_screen or self.depth_attachment is not None:
            gl.glClearDepth(float(depth))
            mask |= gl.GL_DEPTH_BUFFER_BIT
        if viewport is not None:
            gl.glEnable(gl.GL_SCISSOR_TEST)
            gl.glScissor(int(viewport[0]), int(viewport[1]), int(viewport[2]), int(viewport[3]))
            gl.glClear(mask)
            gl.glDisable(gl.GL_SCISSOR_TEST)
        elif mask:
            gl.glClear(mask)

    def read(self, viewport=None, components=3, alignment=1):
        self.use()
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, int(alignment))
        x, y, w, h = viewport if viewport is not None else (0, 0, self.width, self.height)
        fmt = gl.GL_RGB if components == 3 else gl.GL_RGBA
        data = gl.glReadPixels(int(x), int(y), int(w), int(h), fmt, gl.GL_UNSIGNED_BYTE)
        return bytes(data)

    def release(self):
        if self.id and not self.is_screen:
            if self.ctx._bound_fbo == self.id:
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
                self.ctx._bound_fbo = 0
            gl.glDeleteFramebuffers(1, [self.id])
            self.id = 0


class GLContext:
    """Thin native OpenGL 4.1 Core context wrapper over the active pygame-ce GL context."""

    def __init__(self, debug=False):
        if debug:
            OpenGL.ERROR_CHECKING = True
            OpenGL.ERROR_LOGGING = True

        version = gl.glGetString(gl.GL_VERSION)
        renderer = gl.glGetString(gl.GL_RENDERER)
        vendor = gl.glGetString(gl.GL_VENDOR)
        self.info = {
            "GL_VERSION": version.decode("utf-8", errors="replace") if version else "Unknown",
            "GL_RENDERER": renderer.decode("utf-8", errors="replace") if renderer else "Unknown",
            "GL_VENDOR": vendor.decode("utf-8", errors="replace") if vendor else "Unknown",
            "GL_MAX_TEXTURE_SIZE": int(gl.glGetIntegerv(gl.GL_MAX_TEXTURE_SIZE)),
        }
        try:
            self.max_anisotropy = float(gl.glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT))
        except Exception:
            self.max_anisotropy = 1.0

        self._bound_program = 0
        self._bound_fbo = 0
        max_units = int(gl.glGetIntegerv(gl.GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS))
        self._scratch_tex_unit = max(15, min(max_units - 1, 31))
        self._viewport = (0, 0, 1, 1)
        self._depth_enabled = False
        self._blend_enabled = False
        self._blend_func = None
        self.draw_calls = 0
        self.program_binds = 0
        self.fbo_binds = 0
        self.screen = Framebuffer(self, is_screen=True)

        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_CULL_FACE)

    def reset_stats(self):
        self.draw_calls = 0
        self.program_binds = 0
        self.fbo_binds = 0

    def flush(self):
        gl.glFlush()

    def finish(self):
        gl.glFinish()

    @property
    def viewport(self):
        return self._viewport

    @viewport.setter
    def viewport(self, rect):
        rect = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        if rect != self._viewport:
            gl.glViewport(*rect)
            self._viewport = rect

    def enable_only(self, flags):
        want_depth = bool(flags & DEPTH_TEST)
        want_blend = bool(flags & BLEND)
        if want_depth != self._depth_enabled:
            (gl.glEnable if want_depth else gl.glDisable)(gl.GL_DEPTH_TEST)
            self._depth_enabled = want_depth
        if want_blend != self._blend_enabled:
            (gl.glEnable if want_blend else gl.glDisable)(gl.GL_BLEND)
            self._blend_enabled = want_blend

    def disable(self, flags):
        if (flags & DEPTH_TEST) and self._depth_enabled:
            gl.glDisable(gl.GL_DEPTH_TEST)
            self._depth_enabled = False
        if (flags & BLEND) and self._blend_enabled:
            gl.glDisable(gl.GL_BLEND)
            self._blend_enabled = False

    @property
    def blend_func(self):
        return self._blend_func

    @blend_func.setter
    def blend_func(self, pair):
        if pair != self._blend_func:
            gl.glBlendFunc(pair[0], pair[1])
            self._blend_func = pair

    def program(self, vertex_shader, fragment_shader, name="program"):
        return ShaderProgram(self, vertex_shader, fragment_shader, name=name)

    def buffer(self, data=None, reserve=0, dynamic=False):
        return Buffer(self, data=data, reserve=reserve, dynamic=dynamic)

    def vertex_array(self, program, content=(), index_buffer=None):
        return VertexArray(self, program, content=content, index_buffer=index_buffer)

    def texture(self, size, components=4, data=None, dtype="f1", alignment=1):
        return Texture(self, gl.GL_TEXTURE_2D, size, components, data=data, dtype=dtype, alignment=alignment)

    def texture_array(self, size, components=4, data=None, dtype="f1", alignment=1):
        return Texture(self, gl.GL_TEXTURE_2D_ARRAY, size, components, data=data, dtype=dtype, alignment=alignment)

    def texture3d(self, size, components=4, data=None, dtype="f1", alignment=1):
        return Texture(self, gl.GL_TEXTURE_3D, size, components, data=data, dtype=dtype, alignment=alignment)

    def depth_texture(self, size):
        return Texture(self, gl.GL_TEXTURE_2D, size, components=1, data=None, depth=True, alignment=1)

    def framebuffer(self, color_attachments=(), depth_attachment=None):
        return Framebuffer(self, color_attachments=color_attachments, depth_attachment=depth_attachment)
