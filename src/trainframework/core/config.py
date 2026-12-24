"""Dataclass defaults < recursive YAML parents < parent_by_group < later files < CLI."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections import defaultdict
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

from omegaconf import OmegaConf

from ..utils.file import save_atomic


def legacy_ema_uses_cpu(device):
    return device is not None and re.fullmatch(r"cpu(?::[0-9]+)?", device) is not None


def _iter_config_layers(path, parents=()):
    path = Path(path).expanduser().resolve()
    if path in parents:
        raise ValueError(f"Circular _base_: {' -> '.join(map(str, (*parents, path)))}")
    yaml_config = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    if not isinstance(yaml_config, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")
    bases = yaml_config.pop("_base_", None) or []
    for base in [bases] if isinstance(bases, str) else bases:
        yield from _iter_config_layers(path.parent / base, (*parents, path))
    yield path, yaml_config


def _get_field_default(config_field):
    return (
        config_field.default_factory()
        if config_field.default_factory is not MISSING
        else config_field.default
    )


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("true", "yes", "1", "t", "y"):
        return True
    if str(value).lower() in ("false", "no", "0", "f", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got {value!r}")


def _build_argument_spec(annotation):
    if type(None) in get_args(annotation):
        annotation = next(t for t in get_args(annotation) if t is not type(None))
    if get_origin(annotation) is list:
        return {"type": get_args(annotation)[0], "nargs": "+"}
    if annotation is bool:
        return {"type": _parse_bool, "nargs": "?", "const": True}
    return {"type": annotation}


def _is_config_group(config_field):
    return "registry" in config_field.metadata or "group" in config_field.metadata


def _iter_config_entries(yaml_config, roles):
    for key, value in yaml_config.items():
        if key in roles and isinstance(value, dict):
            for name, item in value.items():
                yield f"{key}.{name}", item
        else:
            yield key, value


def _resolve_component_name(group_name, name, cls, config_layers, argv, alias=None):
    """Read only registration names before the component schemas are available."""
    keys = [name, f"{group_name}.{name}"]
    if alias:
        keys.append(alias)
    value = getattr(cls, name, None)
    for _, yaml_config in config_layers:
        for key, item in _iter_config_entries(
            yaml_config, {group_name, name.removesuffix("_type")}
        ):
            if key in keys:
                value = item
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(*_build_cli_flags(keys), dest="component_name", default=value)
    chosen = parser.parse_known_args(argv)[0].component_name
    if isinstance(chosen, str) and "${" in chosen:
        merged = OmegaConf.merge({}, *(yaml_config for _, yaml_config in config_layers))
        merged[name] = chosen
        chosen = merged[name]
    if not isinstance(chosen, str) or not chosen:
        raise ValueError(f"Missing or invalid component selector {name}")
    return chosen


def _build_cli_flags(keys):
    return list(
        dict.fromkeys(
            f"--{variant}" for key in keys for variant in (key, key.replace("_", "-"))
        )
    )


class _ConfigSchema:
    def __init__(self, groups, aliases):
        self.groups = groups
        self.fields_by_path = {}
        self.field_owners = defaultdict(list)
        self.optional = set()
        self.aliases = aliases
        self.registries = {}
        for group_name, cls in groups.items():
            if not isinstance(cls, type) or not is_dataclass(cls):
                raise TypeError(f"{group_name}: expected a dataclass type, got {cls!r}")
            type_hints = get_type_hints(cls)
            for config_field in fields(cls):
                if "registry" in config_field.metadata:
                    self.registries[f"{group_name}.{config_field.name}_type"] = (
                        config_field.metadata["registry"]
                    )
                if not config_field.init or _is_config_group(config_field):
                    continue
                path = f"{group_name}.{config_field.name}"
                if path in aliases:
                    raise ValueError(
                        f"Configuration field {path} conflicts with alias for {aliases[path]}"
                    )
                if (
                    type(None) in get_args(type_hints[config_field.name])
                    or config_field.default is None
                ):
                    self.optional.add(path)
                self.fields_by_path[path] = (
                    config_field,
                    _build_argument_spec(type_hints[config_field.name]),
                )
                self.field_owners[config_field.name].append(path)

    def resolve_field_path(self, key):
        key = self.aliases.get(key, key)
        if key in self.fields_by_path:
            return key
        options = self.field_owners.get(key, [])
        if len(options) > 1:
            raise ValueError(f"Ambiguous key '{key}'; use {' or '.join(options)}")
        return options[0] if options else None

    def _belongs_to_other_component(self, key, active_selectors):
        group, _, name = key.partition(".")
        selector = self.aliases.get(f"{group}.type")
        if selector not in active_selectors:
            return False
        component_cls = self.registries[selector].get(active_selectors[selector])
        return any(
            config_field.name == name
            for config_field in fields(component_cls.config_cls)
        )

    def parse_cli_args(self, argv):
        parser = argparse.ArgumentParser(
            allow_abbrev=False, argument_default=argparse.SUPPRESS
        )
        names = defaultdict(list)
        for path, (config_field, _) in self.fields_by_path.items():
            names[path].append(path)
            if len(self.field_owners[config_field.name]) == 1:
                names[path].append(config_field.name)
        for alias, path in self.aliases.items():
            if path in self.fields_by_path:
                names[path].append(alias)
        extra_flags = defaultdict(list)
        for path, (config_field, _) in self.fields_by_path.items():
            aliases = config_field.metadata.get("aliases", [])
            for flag in [aliases] if isinstance(aliases, str) else aliases:
                if flag.removeprefix("--").replace("-", "_") not in self.field_owners:
                    extra_flags[flag].append(path)
        for path, (config_field, argument_spec) in self.fields_by_path.items():
            flags = _build_cli_flags(names[path]) + [
                flag for flag, paths in extra_flags.items() if paths == [path]
            ]
            parser.add_argument(
                *flags,
                dest=path,
                help=config_field.metadata.get("help"),
                **argument_spec,
            )
            if config_field.default is True:
                negated = [
                    key.removesuffix(config_field.name) + "no_" + config_field.name
                    for key in names[path]
                ]
                parser.add_argument(
                    *_build_cli_flags(negated), dest=path, action="store_false"
                )
        for token in argv:
            if token.startswith("--"):
                self.resolve_field_path(token[2:].split("=", 1)[0].replace("-", "_"))
        return vars(parser.parse_args(argv))

    def resolve_config_values(self, config_layers, argv, inference):
        values = {group_name: {} for group_name in self.groups}
        for path, (config_field, _) in self.fields_by_path.items():
            default = _get_field_default(config_field)
            if default is not MISSING:
                values[path.split(".")[0]][config_field.name] = default
        # A parent can select a different implementation. Only inherit its shared fields.
        active_selectors = {}
        ema_placement = None
        for source, yaml_config in config_layers:
            seen = set()
            entries = list(
                _iter_config_entries(
                    yaml_config, self.groups.keys() | {"train", "dataset", "transform"}
                )
            )
            for key, value in entries:
                path = self.resolve_field_path(key)
                if path in self.registries:
                    active_selectors[path] = value
            for key, value in entries:
                path = self.resolve_field_path(key)
                if path is None:
                    if inference and key.startswith(
                        ("train.", "dataset.", "transform.", "script.")
                    ):
                        continue
                    if self._belongs_to_other_component(key, active_selectors):
                        continue
                    raise KeyError(f"{source}: unknown configuration key {key!r}")
                if path in seen:
                    raise ValueError(f"{source}: duplicate configuration key {path}")
                seen.add(path)
                group_name, name = path.split(".")
                values[group_name][name] = value
            if seen & {"train.ema_device", "train.ema_on_cpu"}:
                ema_placement = (
                    "train.ema_device"
                    if "train.ema_on_cpu" not in seen
                    else "train.ema_on_cpu"
                )
        cli_values = self.parse_cli_args(argv)
        if cli_values.keys() & {"train.ema_device", "train.ema_on_cpu"}:
            ema_placement = (
                "train.ema_on_cpu"
                if "train.ema_on_cpu" in cli_values
                else "train.ema_device"
            )
        for path, value in cli_values.items():
            group_name, name = path.split(".")
            values[group_name][name] = value

        # Resolve unique short names only after CLI overrides.
        merged_config = OmegaConf.create(values)
        for name, paths in self.field_owners.items():
            if len(paths) == 1 and name not in merged_config:
                merged_config[name] = "${" + paths[0] + "}"
        for group_name in values:
            values[group_name] = OmegaConf.to_container(
                merged_config[group_name], resolve=True
            )
        for path, (config_field, argument_spec) in self.fields_by_path.items():
            group = values[path.split(".")[0]]
            if config_field.name not in group:
                raise ValueError(f"Required argument: --{path}")
            item = group[config_field.name]
            if item is None:
                if path not in self.optional:
                    raise ValueError(f"{path} cannot be null")
                continue
            if argument_spec.get("nargs") == "+":
                if not isinstance(item, list):
                    raise ValueError(f"{path} must be a list")
                group[config_field.name] = [argument_spec["type"](x) for x in item]
            elif isinstance(item, (dict, list)):
                raise ValueError(f"{path} must be a scalar")
            elif (
                argument_spec["type"] is int
                and isinstance(item, float)
                and not item.is_integer()
            ):
                raise ValueError(f"{path} must be an integer")
            else:
                group[config_field.name] = argument_spec["type"](item)
        train = values.get("train", {})
        if "ema_device" in train and "ema_on_cpu" in train:
            # 旧設定の EMA 配置を新しいオプションに変換する。
            legacy_device = train.pop("ema_device")
            if ema_placement == "train.ema_device":
                train["ema_on_cpu"] = legacy_ema_uses_cpu(legacy_device)
        return values


class ConfigParser:
    """Resolve named dataclass groups and registered components."""

    def __init__(self, groups, argv=None, *, components=None, inference=False):
        self.argv = list(sys.argv[1:] if argv is None else argv)
        pre_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        pre_parser.add_argument("--exp_config", action="append", default=[])
        options, remaining_args = pre_parser.parse_known_args(self.argv)
        self.exp_configs = options.exp_config
        config_layers = [
            layer for path in self.exp_configs for layer in _iter_config_layers(path)
        ]
        config_classes = dict(groups)
        self.component_classes = {}
        aliases = {}
        parent_by_group = {}
        resolved_component_names = {}
        for selector, registry in (components or {}).items():
            group_name = selector.removesuffix("_type")
            if group_name in config_classes:
                raise ValueError(f"Duplicate configuration group: {group_name}")
            component_name = _resolve_component_name(
                "script",
                selector,
                config_classes["script"],
                config_layers,
                remaining_args,
            )
            resolved_component_names["script", selector] = component_name
            component_cls = registry.get(component_name)
            self.component_classes[group_name] = component_cls
            config_classes[group_name] = component_cls.config_cls
        for group_name, cls in list(config_classes.items()):
            for config_field in fields(cls):
                if not config_field.init or not _is_config_group(config_field):
                    continue
                name = config_field.name
                if name in config_classes:
                    raise ValueError(f"Duplicate configuration group: {name}")
                parent_by_group[name] = group_name
                if "group" in config_field.metadata:
                    config_classes[name] = config_field.metadata["group"]
                    continue
                selector = f"{name}_type"
                aliases[f"{name}.type"] = f"{group_name}.{selector}"
                component_name = _resolve_component_name(
                    group_name,
                    selector,
                    cls,
                    config_layers,
                    remaining_args,
                    f"{name}.type",
                )
                resolved_component_names[group_name, selector] = component_name
                component_cls = config_field.metadata["registry"].get(component_name)
                self.component_classes[name] = component_cls
                config_classes[name] = (
                    cls.get_component_config_cls(name, component_cls)
                    if hasattr(cls, "get_component_config_cls")
                    else component_cls.config_cls
                )
        if inference:
            model = self.component_classes["model"]
            if getattr(model, "inference_config_cls", None):
                if "infer" in config_classes:
                    raise ValueError("Duplicate configuration group: infer")
                config_classes["infer"] = model.inference_config_cls
            aliases.update(
                {
                    "train.seed": "script.seed",
                    "train.use_ema": "script.use_ema",
                    "dataset.sample_rate": "infer.sample_rate",
                }
            )
        schema = _ConfigSchema(config_classes, aliases)
        values = schema.resolve_config_values(config_layers, remaining_args, inference)
        for (group_name, name), component_name in resolved_component_names.items():
            if values[group_name][name] != component_name:
                raise ValueError(
                    f"Selector {group_name}.{name} changed during interpolation; set it explicitly"
                )
        self.groups = {}
        for name, parent in parent_by_group.items():
            child = config_classes[name](**values[name])
            values[parent][name] = child
            self.groups[name] = child
        for group_name, cls in config_classes.items():
            if group_name not in parent_by_group:
                self.groups[group_name] = cls(**values[group_name])
        self.groups = {
            group_name: self.groups[group_name] for group_name in config_classes
        }

    def to_dict(self):
        return {
            name: {
                config_field.name: getattr(obj, config_field.name)
                for config_field in fields(obj)
                if config_field.init and not _is_config_group(config_field)
            }
            for name, obj in self.groups.items()
        }

    def validate_resume_config(self, other):
        old, new = other.to_dict(), self.to_dict()
        require = {
            "script": {"model_type", "dataset_type", "train_jsonl", "train_dir"},
            "train": {
                "learning_rate",
                "optimizer",
                "adam_beta1",
                "adam_beta2",
                "weight_decay",
                "lr_scheduler_type",
                "warmup_steps",
                "num_train_epochs",
                "seed",
                "batch_size",
                "gradient_accumulation_steps",
                "zero_stage",
                "use_ema",
                "ema_decay",
                "ema_power",
                "ema_update_every_steps",
                "ema_update_after_step",
            },
        }
        changed = []
        for group_name in old.keys() | new.keys():
            if type(other.groups.get(group_name)) is not type(
                self.groups.get(group_name)
            ):
                changed.append(group_name)
                continue
            for key in require.get(
                group_name, old[group_name].keys() | new[group_name].keys()
            ):
                if old[group_name].get(key) != new[group_name].get(key):
                    changed.append(f"{group_name}.{key}")
        if changed:
            raise ValueError(
                f"Incompatible resume settings: {', '.join(sorted(changed))}. Use a new output_dir and init_checkpoint."
            )

    def save(self, output_dir, filename="resolved_config.yaml"):
        if os.environ.get("RANK", "0") != "0":
            return
        command = shlex.join(self.argv).replace("\r", r"\r").replace("\n", r"\n")
        lines = [f"# argv: {command}", f"# exp_config: {self.exp_configs}"]
        try:

            def git(*args):
                return subprocess.check_output(
                    ["git", *args], stderr=subprocess.DEVNULL, text=True
                ).strip()

            lines.extend(
                [
                    f"# git_branch: {git('rev-parse', '--abbrev-ref', 'HEAD')}",
                    f"# git_commit: {git('rev-parse', 'HEAD')}",
                    f"# git_dirty: {bool(git('status', '--porcelain', '--untracked-files=no'))}",
                ]
            )
        except (OSError, subprocess.CalledProcessError):
            pass
        for group_name, yaml_config in self.to_dict().items():
            lines.append(f"\n{group_name}:" + (" {}" if not yaml_config else ""))
            lines.extend(
                f"  {key}: {json.dumps(value, ensure_ascii=False)}"
                for key, value in yaml_config.items()
            )
        text = "\n".join(lines) + "\n"
        save_atomic(
            Path(output_dir) / filename,
            ".yaml",
            lambda path: path.write_text(text, encoding="utf-8"),
        )
