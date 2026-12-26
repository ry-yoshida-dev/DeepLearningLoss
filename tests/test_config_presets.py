import dataclasses
from enum import Enum
from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from deep_learning_loss import CTCLoss, LatentKLDivergenceLoss, Loss, LossConfig

CONFIG: Traversable = files("deep_learning_loss") / "config"
SINGLE_LOSSES: dict[str, type[Loss]] = {
    "classification/ctc": CTCLoss,
    "generative/latent_kl_divergence": LatentKLDivergenceLoss,
}


def _handler(preset: Traversable) -> DictConfigHandler:
    config = OmegaConf.create({"loss": OmegaConf.create(preset.read_text())})
    assert isinstance(config, DictConfig)
    return DictConfigHandler(config)


def _folder(config_type: type[LossConfig]) -> Traversable:
    # deep_learning_loss.domains.<domain>[.<family>].config mirrors config/<domain>[/<family>]/.
    folder: Traversable = CONFIG
    for part in config_type.__module__.split(".")[2:-1]:
        folder = folder / part
    return folder


def _method_type(config_type: type[LossConfig]) -> type[Enum]:
    method: object = next(field.default for field in dataclasses.fields(config_type) if field.name == "method")
    assert isinstance(method, Enum)
    return type(method)


def _presets(folder: Traversable) -> list[Traversable]:
    return [entry for entry in folder.iterdir() if entry.name.endswith(".yaml")]


def _parameter_names(preset: Traversable) -> set[str]:
    section = OmegaConf.create(preset.read_text())
    assert isinstance(section, DictConfig)
    parameters = section["parameters"]
    assert isinstance(parameters, DictConfig)
    return {str(name) for name in parameters}


def _field_names(loss_type: type[Loss]) -> set[str]:
    assert dataclasses.is_dataclass(loss_type)
    return {field.name for field in dataclasses.fields(loss_type)}


CONFIG_TYPES: list[type[LossConfig]] = LossConfig.__subclasses__()


def test_every_family_has_a_config() -> None:
    assert len(CONFIG_TYPES) == 16


@pytest.mark.parametrize("config_type", CONFIG_TYPES, ids=lambda config_type: config_type.__name__)
def test_every_method_has_a_preset_of_its_defaults(config_type: type[LossConfig]) -> None:
    folder: Traversable = _folder(config_type)
    method_type: type[Enum] = _method_type(config_type)
    assert sorted(entry.name for entry in _presets(folder)) == sorted(f"{method.value}.yaml" for method in method_type)
    for method in method_type:
        config: LossConfig = _handler(folder / f"{method.value}.yaml").build_dataclass(config_type, "loss")
        defaults: LossConfig = DataclassInitializer.build(config_type, {"method": method.value})
        assert config == defaults
        assert _parameter_names(folder / f"{method.value}.yaml") == _field_names(type(config.build()))
        assert config.build() == defaults.build()


@pytest.mark.parametrize(("name", "loss_type"), SINGLE_LOSSES.items())
def test_single_loss_preset_equals_its_defaults(name: str, loss_type: type[Loss]) -> None:
    preset: Traversable = CONFIG
    for part in f"{name}.yaml".split("/"):
        preset = preset / part
    section = OmegaConf.create(preset.read_text())
    assert isinstance(section, DictConfig)
    assert {str(name) for name in section} == _field_names(loss_type)
    assert _handler(preset).build_dataclass(loss_type, "loss") == loss_type()
