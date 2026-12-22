"""Framework registries. Concrete components are registered by their own packages."""

from dataclasses import is_dataclass
from importlib import import_module

__all__ = ["BACKBONES", "DATASETS", "FLOWS", "MODELS", "TRANSFORMS", "Registry"]


class Registry:
    """名前 -> クラス の対応表。"""

    def __init__(self, name: str):
        self.name = name
        self._items: dict[str, type | str] = {}

    def register(self, name: str | None = None):
        def deco(cls: type) -> type:
            key = name or cls.__name__
            if (
                key in self._items
                and self._items[key] != f"{cls.__module__}:{cls.__name__}"
            ):
                raise KeyError(
                    f"[{self.name}] '{key}' は登録済みです: {self._items[key]}"
                )
            config_cls = getattr(cls, "config_cls", None)
            if config_cls is not None and not (
                isinstance(config_cls, type) and is_dataclass(config_cls)
            ):
                raise TypeError(
                    f"[{self.name}] {cls.__name__}.config_cls は dataclass のクラス（インスタンスではなく）にしてください: {config_cls!r}"
                )
            self._items[key] = cls
            return cls

        return deco

    def register_lazy(self, name: str, target: str):
        if name in self._items:
            raise KeyError(f"[{self.name}] duplicate registration: {name}")
        self._items[name] = target

    def get(self, name: str) -> type:
        if name not in self._items:
            raise KeyError(
                f"[{self.name}] 未登録の名前 '{name}'。登録済み: {sorted(self._items)}"
                "（そのクラスを定義したモジュールを __init__.py で import しているか確認してください）"
            )
        item = self._items[name]
        if isinstance(item, str):
            module, attr = item.split(":", 1)
            item = getattr(import_module(module), attr)
            self._items[name] = item
        return item

    def __contains__(self, name):
        return name in self._items

    def keys(self):
        return sorted(self._items)

    def __repr__(self):
        return f"Registry({self.name!r}, {self.keys()})"


DATASETS = Registry("datasets")
MODELS = Registry("models")
BACKBONES = Registry("backbones")
FLOWS = Registry("flows")
TRANSFORMS = Registry("transforms")
