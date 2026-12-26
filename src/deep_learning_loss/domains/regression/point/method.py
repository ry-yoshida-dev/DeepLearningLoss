from enum import Enum


class PointLossMethod(Enum):
    """
    Point loss, written by value in a config section.

    Attributes
    ----------
    CHARBONNIER
        ``CharbonnierLoss``: Differentiable absolute error; common in image restoration such as super-resolution.
    HUBER
        ``HuberLoss``: MSE for small errors and MAE for large ones; robust to outliers with a tunable threshold.
    LOG_COSH
        ``LogCoshLoss``: Smooth loss between MSE and MAE; robust to outliers without a threshold to tune.
    MAE
        ``MAELoss``: Mean absolute error; robust to outliers, predicting the conditional median.
    MAPE
        ``MAPELoss``: Absolute percentage error; a scale-free error for targets far from zero.
    MSE
        ``MSELoss``: Default regression loss; predicts the conditional mean, and large errors dominate.
    MSLE
        ``MSLELoss``: Squared error of log values; penalizes relative errors of non-negative targets spanning
        magnitudes.
    PINBALL
        ``PinballLoss``: Quantile loss; trains a prediction of one quantile, such as a bound of a prediction interval.
    SMAPE
        ``SMAPELoss``: Symmetric percentage error in [0, 2]; a bounded, scale-free error for forecasting.
    """

    CHARBONNIER = "charbonnier"
    HUBER = "huber"
    LOG_COSH = "log_cosh"
    MAE = "mae"
    MAPE = "mape"
    MSE = "mse"
    MSLE = "msle"
    PINBALL = "pinball"
    SMAPE = "smape"
