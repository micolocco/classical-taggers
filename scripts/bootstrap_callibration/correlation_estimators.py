"""Correlation estimators to compare two flavour tagging calibrations, explained in correlation_estimators.md.

bootstrap_combine_tagger.py uses them for the per-event correlations between the combinations of both calibrations on
every bootstrap sample, bootstrap_results.py for the correlations between the bootstrap replicas of both calibrations.

Every estimator takes two equally long arrays x and y. Except for Pearson, the estimators measure something different
from the Pearson correlation, so they are compared via their gaussian equivalent (gaussian_equivalent): the Pearson
correlation of a bivariate normal distribution for which the estimator has the same value. For bivariate normal data all
gaussian equivalents agree, deviations between them show in which way the data is not bivariate normal.
"""
import numpy as np
from scipy import stats
from scipy.special import digamma, ndtri
from scipy.spatial import KDTree


def pearson(x, y):
    """Pearson correlation of x and y"""
    return np.corrcoef(x, y)[0, 1]


def spearman(x, y):
    """Spearman rank correlation: Pearson correlation of the ranks of x and y (average ranks for ties)"""
    return pearson(stats.rankdata(x), stats.rankdata(y))


def kendall(x, y):
    """Kendall's tau-b: (concordant - discordant pairs) / number of pairs, corrected for ties"""
    return stats.kendalltau(x, y).statistic


def normal_scores(x):
    """Normal scores Φ⁻¹(rank / (n + 1)) of x, i.e. x transformed to a standard normal distribution via its ranks"""
    return ndtri(stats.rankdata(x) / (len(x) + 1))


def gaussian_rank(x, y):
    """Gaussian rank correlation: Pearson correlation of the normal scores of x and y"""
    return pearson(normal_scores(x), normal_scores(y))


def biweight_midcorrelation(x, y, c=9):
    """Biweight midcorrelation: Pearson correlation around the medians, in which every value is weighted with Tukey's
    biweight (1 - u²)² of its distance u to the median in units of c median absolute deviations. Values further than c
    median absolute deviations from the median get weight 0, so single outliers do not change the result."""
    def weighted(v):
        v = np.asarray(v, dtype=float)
        median = np.median(v)
        u = (v - median) / (c * np.median(np.abs(v - median)))
        return (v - median) * (1 - u**2)**2 * (np.abs(u) < 1)

    a, b = weighted(x), weighted(y)
    return np.sum(a * b) / np.sqrt(np.sum(a**2) * np.sum(b**2))


def correlation_ratio(x, y, n_bins=100):
    """Correlation ratio η of y given x: sqrt(Var(E[y|x]) / Var(y)).

    E[y|x] is estimated as the mean of y in n_bins bins of x with equal numbers of events. η = |Pearson| if E[y|x] is
    linear in x and η > |Pearson| otherwise, so the difference shows how non-linear the relation is.
    """
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    # Bin of every event from the rank of x, events with the same x end up in the same bin
    bin_index = ((stats.rankdata(x, method='min') - 1) * n_bins // len(x)).astype(int)
    counts = np.bincount(bin_index)
    filled = counts > 0
    bin_means = np.bincount(bin_index, weights=y)[filled] / counts[filled]
    return np.sqrt(np.sum(counts[filled] * (bin_means - y.mean())**2) / np.sum((y - y.mean())**2))


def _abs_difference_row_sums(v):
    """Σ_j |v_i - v_j| for every i, computed from the sorted values.

    For the k-th smallest value (k = 0, 1, ...) with the cumulative sum C_k of the sorted values up to it and the total
    sum T: Σ_{j<k} (v_k - v_j) + Σ_{j>k} (v_j - v_k) = (2k + 2 - n) v_k + T - 2 C_k
    """
    order = np.argsort(v)
    v_sorted = v[order]
    k = np.arange(len(v))
    cumsum = np.cumsum(v_sorted)
    row_sums = np.empty(len(v))
    row_sums[order] = (2*k + 2 - len(v)) * v_sorted + cumsum[-1] - 2*cumsum
    return row_sums


def _sum_abs_products(x, y):
    """Σ_{i,j} |x_i - x_j| |y_i - y_j| in O(n log² n) instead of O(n²).

    With the events sorted by x, every pair i < j contributes (x_j - x_i) |y_j - y_i|, which is +(x_j - x_i)(y_j - y_i)
    if y_i <= y_j and -(x_j - x_i)(y_j - y_i) otherwise. For every j, the sum over the i < j with y_i <= y_j only needs
    the sums of 1, x_i, y_i and x_i y_i over those i. They are collected like in a merge sort: the events are split into
    blocks of 1, 2, 4, ... events and the events of every left block are added to the ones of the right block next to
    it, so every pair i < j is counted exactly once.
    """
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    n = len(x)
    y_rank = (stats.rankdata(y, method='min') - 1).astype(np.int64)  # equal y get the same rank
    terms = np.array([np.ones(n), x, y, x * y])
    below = np.zeros_like(terms)  # sums of terms over all i < j with y_i <= y_j
    position = np.arange(n)
    size = 1
    while size < n:
        block = position // size
        left, right = block % 2 == 0, block % 2 == 1
        pair = block // 2
        # Sort the left blocks by (pair, y rank), then the events of each left block with y <= y_j are a contiguous
        # range of the sorted array, found with searchsorted for every event j of the right block of the same pair
        key_left = pair[left] * n + y_rank[left]
        sort_left = np.argsort(key_left, kind='stable')
        key_left = key_left[sort_left]
        cumsum_left = np.concatenate([np.zeros((4, 1)), np.cumsum(terms[:, left][:, sort_left], axis=1)], axis=1)
        start = np.searchsorted(key_left, pair[right] * n, side='left')
        stop = np.searchsorted(key_left, pair[right] * n + y_rank[right], side='right')
        below[:, right] += cumsum_left[:, stop] - cumsum_left[:, start]
        size *= 2
    before = np.concatenate([np.zeros((4, 1)), np.cumsum(terms, axis=1)[:, :-1]], axis=1)  # sums over all i < j

    def pair_sum(sums):
        """Σ_i (x_j - x_i)(y_j - y_i) over the events i whose sums of 1, x_i, y_i and x_i y_i are given, for every j"""
        return sums[0]*x*y - x*sums[2] - y*sums[1] + sums[3]

    # Σ_{i<j} (x_j - x_i)|y_j - y_i| = Σ_{y_i <= y_j} - Σ_{y_i > y_j} = 2 Σ_{y_i <= y_j} - Σ_{all i < j},
    # times 2 for the pairs i > j
    return 2 * np.sum(2*pair_sum(below) - pair_sum(before))


def distance_correlation(x, y):
    """Distance correlation (Székely et al. 2007) of x and y, which is 0 if and only if x and y are independent.

    With a_ij = |x_i - x_j| and b_ij = |y_i - y_j|, the squared distance covariance is
        dCov²(x, y) = Σ_ij a_ij b_ij / n² + Σ_ij a_ij Σ_ij b_ij / n⁴ - 2 Σ_i (Σ_j a_ij)(Σ_j b_ij) / n³
    and the distance correlation dCor = sqrt(dCov²(x, y) / sqrt(dCov²(x, x) dCov²(y, y))). The pair sums are computed
    in O(n log² n) (_sum_abs_products, _abs_difference_row_sums), so all events can be used.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    y = np.asarray(y, dtype=float) - np.mean(y)
    n = len(x)
    a_rows, b_rows = _abs_difference_row_sums(x), _abs_difference_row_sums(y)

    def dcov2(sum_ab, a_rows, b_rows):
        return sum_ab / n**2 + a_rows.sum() * b_rows.sum() / n**4 - 2 * np.dot(a_rows, b_rows) / n**3

    dcov2_xy = dcov2(_sum_abs_products(x, y), a_rows, b_rows)
    # Σ_ij (x_i - x_j)² = 2n Σ_i x_i² for centred x
    dcov2_xx = dcov2(2 * n * np.sum(x**2), a_rows, a_rows)
    dcov2_yy = dcov2(2 * n * np.sum(y**2), b_rows, b_rows)
    return np.sqrt(max(dcov2_xy, 0) / np.sqrt(dcov2_xx * dcov2_yy))


def information_coefficient(x, y, k=3, seed=0):
    """Information coefficient of correlation sqrt(1 - exp(-2 I)) (Linfoot 1957) of the mutual information I of x and y.

    I is estimated with the k-nearest-neighbour estimator of Kraskov et al. (2004, algorithm 1) on the normal scores of x
    and y. I does not change under monotone transformations of x or y, the normal scores only make the estimate more
    precise. The estimator needs distinct points: events drawn several times by the bootstrap would be each other's
    nearest neighbours and fake a strong dependence, so only distinct events are used, and the remaining ties in x or y
    are broken in a random order (seed).
    """
    x, y = np.unique(np.column_stack([x, y]), axis=0).T
    n = len(x)
    shuffle = np.random.default_rng(seed).permutation(n)

    def untied_normal_scores(v):
        ranks = np.empty(n)
        ranks[shuffle] = stats.rankdata(np.asarray(v)[shuffle], method='ordinal')
        return ndtri(ranks / (n + 1))

    u, v = untied_normal_scores(x), untied_normal_scores(y)
    points = np.column_stack([u, v])
    # Distance to the k-th neighbour in the maximum norm, the first neighbour is the point itself
    eps = KDTree(points).query(points, k=k + 1, p=np.inf)[0][:, -1]

    def n_within(w):
        """Number of other points with |w_j - w_i| < eps_i for every i"""
        w_sorted = np.sort(w)
        return np.searchsorted(w_sorted, w + eps, side='left') - np.searchsorted(w_sorted, w - eps, side='right') - 1

    mutual_information = digamma(k) + digamma(n) - np.mean(digamma(n_within(u) + 1) + digamma(n_within(v) + 1))
    return np.sqrt(1 - np.exp(-2 * max(mutual_information, 0)))


def dcor_bivariate_normal(rho):
    """Distance correlation of a bivariate normal distribution with Pearson correlation rho (Székely et al. 2007,
    theorem 7)"""
    rho = np.abs(rho)
    numerator = rho*np.arcsin(rho) + np.sqrt(1 - rho**2) - rho*np.arcsin(rho/2) - np.sqrt(4 - rho**2) + 1
    return np.sqrt(np.clip(numerator, 0, None) / (1 + np.pi/3 - np.sqrt(3)))


def biweight_bivariate_normal(rho, c=9):
    """Biweight midcorrelation of a bivariate normal distribution with Pearson correlation rho.

    It is about 1% smaller than rho, as the biweight is not linear. Computed as E[ψ(x)ψ(y)] / E[ψ(x)²] with the biweight
    ψ(u) = u (1 - (u / (c MAD))²)² of biweight_midcorrelation and y = rho x + sqrt(1 - rho²) z, using a gaussian
    quadrature over the independent standard normal x and z.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(100)
    weights = weights / np.sum(weights)
    cut = c * ndtri(0.75)  # c median absolute deviations of the standard normal distribution

    def psi(u):
        return u * (1 - (u / cut)**2)**2 * (np.abs(u) < cut)

    x, z = np.meshgrid(nodes, nodes, indexing='ij')
    pair_weights = np.outer(weights, weights)
    expectations = [np.sum(pair_weights * psi(x) * psi(r*x + np.sqrt(1 - r**2)*z)) for r in np.atleast_1d(rho)]
    return np.array(expectations) / np.sum(weights * psi(nodes)**2)


# |rho| grid to invert dcor_bivariate_normal and biweight_bivariate_normal, which both rise monotonically from 0 at
# rho = 0 to 1 at |rho| = 1
RHO_GRID = np.linspace(0, 1, 1001)
DCOR_GRID = dcor_bivariate_normal(RHO_GRID)
BIWEIGHT_GRID = biweight_bivariate_normal(RHO_GRID)


def gaussian_equivalent(estimator, value, pearson_value):
    """Pearson correlation of a bivariate normal distribution for which the estimator has the given value.

    Pearson and Gaussian rank estimate this correlation directly. Spearman and Kendall are converted with
    ρ = 2 sin(π ρ_S / 6) and ρ = sin(π τ / 2), the biweight midcorrelation and the distance correlation by inverting
    biweight_bivariate_normal and dcor_bivariate_normal. The distance correlation, the information coefficient and the
    correlation ratios η are always positive and get the sign of the Pearson correlation.

    Args:
        estimator: name of the estimator, a key of ESTIMATOR_LABELS or 'eta_...' for a correlation ratio
        value: value(s) of the estimator
        pearson_value: Pearson correlation(s) of the same data
    """
    if estimator == 'spearman':
        return 2 * np.sin(np.pi * value / 6)
    if estimator == 'kendall':
        return np.sin(np.pi * value / 2)
    if estimator == 'biweight':
        return np.sign(value) * np.interp(np.abs(value), BIWEIGHT_GRID, RHO_GRID)
    if estimator == 'dcor':
        return np.sign(pearson_value) * np.interp(value, DCOR_GRID, RHO_GRID)
    if estimator == 'infocoef' or estimator.startswith('eta'):
        return np.sign(pearson_value) * value
    return value


ESTIMATOR_LABELS = {
    'pearson':   'Pearson correlation',
    'spearman':  'Spearman correlation',
    'kendall':   r'Kendall $\tau_b$',
    'gaussrank': 'Gaussian rank correlation',
    'biweight':  'Biweight midcorrelation',
    'dcor':      'Distance correlation',
    'infocoef':  'Information coefficient',
}

# Estimators of the per-event correlations between both combinations (bootstrap_combine_tagger.py). They are stored as
# '<column>_<name>' next to the Pearson correlation '<column>', together with the correlation ratios of both directions.
PER_EVENT_ESTIMATORS = {
    'spearman':  spearman,
    'kendall':   kendall,
    'gaussrank': gaussian_rank,
    'dcor':      distance_correlation,
    'infocoef':  information_coefficient,
}

# Estimators of the correlation between the bootstrap replicas of both calibrations (bootstrap_results.py)
REPLICA_ESTIMATORS = {
    'pearson':   pearson,
    'spearman':  spearman,
    'kendall':   kendall,
    'gaussrank': gaussian_rank,
    'biweight':  biweight_midcorrelation,
}
