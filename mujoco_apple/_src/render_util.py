"""Render context stubs for mujoco_apple."""

from __future__ import annotations

from typing import Any

from mujoco_apple._src.types import RenderContext


def create_render_context(*args: Any, **kwargs: Any) -> RenderContext:
  del args, kwargs
  return RenderContext()
