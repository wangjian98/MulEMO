#!/usr/bin/env python3
"""
屏蔽 user-site 里那个与 torch 2.11.0+cu128 不兼容的 torchvision。

现象：~/.local/site-packages/torchvision 是给别的 torch 构建装的，
      import torchvision 直接报 "operator torchvision::nms does not exist"，
      而 transformers 5.x 在 import processing_utils -> image_utils 时会硬 import
      torchvision.transforms.functional，导致整个 transformers 用不了。

做法：把 torchvision 相关的子模块替换成"万能占位模块"（任何属性访问都返回一个
      哑对象）。本任务只做音频 CTC 推理，不会真的调用任何 torchvision API。
"""
import sys
import types
import importlib.machinery as _im


class _AnyMeta(type):
    """让 _Any.NEAREST_EXACT 这种"类属性访问"也能拿到哑对象"""

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any


class _Any(metaclass=_AnyMeta):
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return _Any

    def __call__(self, *a, **k):
        return _Any()


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any


def _mk(name):
    m = _StubModule(name)
    m.__spec__ = _im.ModuleSpec(name, None, is_package=True)
    m.__path__ = []
    m.__version__ = "0.0.0"
    sys.modules[name] = m
    return m


def apply():
    names = [
        "torchvision",
        "torchvision.transforms",
        "torchvision.transforms.functional",
        "torchvision.transforms.functional_tensor",
        "torchvision.transforms.v2",
        "torchvision.transforms.v2.functional",
        "torchvision.io",
        "torchvision.ops",
    ]
    made = {}
    for n in names:
        if n in sys.modules and not isinstance(sys.modules[n], _StubModule):
            del sys.modules[n]
        made[n] = _mk(n)
    for n in names:
        if "." in n:
            parent, child = n.rsplit(".", 1)
            setattr(made[parent], child, made[n])
    return made


apply()
