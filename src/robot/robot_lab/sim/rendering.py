"""MuJoCo renderer with a macOS offline CGL pixel-format fallback (from track4-sim-resources
``labs/arm_perception/rendering.py``).

MuJoCo 4.0.1 requests an accelerated multisampled display format by default.
An offline renderer can remain available when there is no CoreGraphics display.
This changes context creation only; all RGB/depth still comes from MuJoCo.
"""
import ctypes
import sys
import threading

import mujoco

_CONTEXT_LOCK = threading.Lock()


def make_renderer(model, width=320, height=240):
    with _CONTEXT_LOCK:
        try:
            return mujoco.Renderer(model, width=width, height=height)
        except Exception as error:
            if sys.platform != "darwin":
                raise
            from mujoco.cgl import GLContext, cgl
            if not isinstance(error, cgl.CGLError):
                raise

        class OfflineContext(GLContext):
            def __init__(self, *_):
                self._pix = cgl.CGLPixelFormatObj()
                self._context = cgl.CGLContextObj()
                # Allow offline renderers; request RGB and depth without requiring
                # accelerated or multisampled display capabilities.
                values = (96, 8, 24, 12, 24, 0)
                attributes = (ctypes.c_int * len(values))(*values)
                count = cgl.GLint()
                cgl.CGLChoosePixelFormat(attributes, ctypes.byref(self._pix), ctypes.byref(count))
                cgl.CGLCreateContext(self._pix, 0, ctypes.byref(self._context))

        from mujoco.rendering.classic import gl_context
        original = gl_context.GLContext
        try:
            gl_context.GLContext = OfflineContext
            return mujoco.Renderer(model, width=width, height=height)
        finally:
            gl_context.GLContext = original
