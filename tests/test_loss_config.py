import inspect
from enum import Enum

import pytest

import deep_learning_loss
from deep_learning_loss import (
    ClassificationLoss,
    ClassificationLossConfig,
    ClassificationLossMethod,
    FocalLoss,
    HuberLoss,
    Loss,
    MSELoss,
    PointLoss,
    PointLossConfig,
    PointLossMethod,
    QuantileLoss,
)


def test_config_builds_the_loss_of_its_method() -> None:
    assert PointLossConfig(PointLossMethod.HUBER, {"delta": 0.5}).build() == HuberLoss(delta=0.5)
    assert ClassificationLossConfig(ClassificationLossMethod.FOCAL).build() == FocalLoss()


def test_missing_method_and_parameters_take_the_family_default() -> None:
    assert PointLossConfig().build() == MSELoss()


def test_configs_are_equal_when_they_build_equal_losses() -> None:
    explicit = PointLossConfig(PointLossMethod.HUBER, {"delta": 1.0})
    implicit = PointLossConfig(PointLossMethod.HUBER)
    assert explicit == implicit
    assert hash(explicit) == hash(implicit)
    assert explicit != PointLossConfig(PointLossMethod.MAE)
    assert explicit != ClassificationLossConfig()


def test_invalid_parameters_are_rejected_on_construction() -> None:
    with pytest.raises(ValueError, match="delta"):
        PointLossConfig(PointLossMethod.HUBER, {"delta": -1.0})
    with pytest.raises(ValueError):
        PointLossConfig(PointLossMethod.HUBER, {"unknown": 1.0})


def test_a_method_of_another_family_is_rejected() -> None:
    with pytest.raises(TypeError, match="PointLossMethod"):
        PointLossConfig(ClassificationLossMethod.FOCAL)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_type_of_finds_the_registered_loss_class() -> None:
    assert PointLoss.type_of(PointLossMethod.HUBER) is HuberLoss
    assert ClassificationLoss.type_of(ClassificationLossMethod.FOCAL) is FocalLoss


def test_every_concrete_loss_of_a_family_is_registered() -> None:
    families: list[type[Loss]] = [
        member
        for member in vars(deep_learning_loss).values()
        if inspect.isclass(member)
        and issubclass(member, Loss)
        and inspect.isabstract(member)
        and "type_of" in vars(member)
    ]
    assert len(families) == 16
    registered: set[type[Loss]] = set(Loss._types.values())  # pyright: ignore[reportPrivateUsage]
    for member in vars(deep_learning_loss).values():
        if inspect.isclass(member) and not inspect.isabstract(member):
            if any(issubclass(member, family) for family in families):
                assert member in registered, member.__name__


def test_a_method_registers_only_one_loss() -> None:
    with pytest.raises(TypeError, match="already has the loss"):

        class _DuplicateLoss(PointLoss, method=PointLossMethod.MSE):  # pyright: ignore[reportUnusedClass]
            pass


def test_parameters_of_the_wrong_type_are_rejected() -> None:
    with pytest.raises(TypeError, match="delta"):
        HuberLoss(delta="1.0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="levels"):
        QuantileLoss(levels=[0.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match=r"levels\[1\]"):
        QuantileLoss(levels=(0.5, 1.0))


class _UnregisteredMethod(Enum):
    NOTHING = "nothing"


def test_a_method_without_a_loss_is_rejected() -> None:
    with pytest.raises(LookupError, match="no registered loss"):
        PointLoss.type_of(_UnregisteredMethod.NOTHING)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_a_method_naming_a_loss_of_another_family_is_rejected() -> None:
    with pytest.raises(TypeError, match="not a PointLoss"):
        PointLoss.type_of(ClassificationLossMethod.FOCAL)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
