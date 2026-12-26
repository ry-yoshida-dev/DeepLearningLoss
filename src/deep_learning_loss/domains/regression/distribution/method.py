from enum import Enum


class DistributionLossMethod(Enum):
    """
    Distribution loss, written by value in a config section.

    Attributes
    ----------
    BETA
        ``BetaNLLLoss``: Likelihood of values strictly between 0 and 1, such as rates, proportions or probabilities.
    GAMMA
        ``GammaNLLLoss``: Likelihood of positive, right-skewed values, such as durations, amounts or rainfall.
    GAUSSIAN
        ``GaussianNLLLoss``: Default regression with uncertainty; predicts a mean and a standard deviation for each
        value.
    GAUSSIAN_CRPS
        ``GaussianCRPSLoss``: Continuous ranked probability score of a Gaussian; regression with uncertainty, robust
        where the likelihood is not.
    GAUSSIAN_MIXTURE
        ``GaussianMixtureNLLLoss``: Mixture density network likelihood; regression whose targets have several plausible
        values.
    LAPLACE
        ``LaplaceNLLLoss``: Regression with uncertainty, robust to outliers; the likelihood counterpart of the MAE.
    LOG_NORMAL
        ``LogNormalNLLLoss``: Likelihood of positive values spanning orders of magnitude, such as prices, incomes or
        latencies.
    NEGATIVE_BINOMIAL
        ``NegativeBinomialNLLLoss``: Likelihood of overdispersed counts, whose variance exceeds their mean, such as
        intermittent demand.
    POISSON
        ``PoissonNLLLoss``: Default likelihood of counts, such as demand or events, whose variance equals their mean.
    QUANTILE
        ``QuantileLoss``: Pinball loss averaged over several quantile levels; distribution-free forecasts and prediction
        intervals.
    STUDENT_T
        ``StudentTNLLLoss``: Heavy-tailed regression with uncertainty; a Gaussian likelihood robust to outliers.
    ZERO_INFLATED_NEGATIVE_BINOMIAL
        ``ZeroInflatedNegativeBinomialNLLLoss``: Likelihood of overdispersed counts with excess zeros, such as single-
        cell gene expression or intermittent demand.
    ZERO_INFLATED_POISSON
        ``ZeroInflatedPoissonNLLLoss``: Likelihood of counts with excess zeros, such as sparse sales or rare events,
        around a Poisson.
    """

    BETA = "beta"
    GAMMA = "gamma"
    GAUSSIAN = "gaussian"
    GAUSSIAN_CRPS = "gaussian_crps"
    GAUSSIAN_MIXTURE = "gaussian_mixture"
    LAPLACE = "laplace"
    LOG_NORMAL = "log_normal"
    NEGATIVE_BINOMIAL = "negative_binomial"
    POISSON = "poisson"
    QUANTILE = "quantile"
    STUDENT_T = "student_t"
    ZERO_INFLATED_NEGATIVE_BINOMIAL = "zero_inflated_negative_binomial"
    ZERO_INFLATED_POISSON = "zero_inflated_poisson"
