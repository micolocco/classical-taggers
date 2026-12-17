"""Compare the bootstrap results of two flavour tagging calibrations (e.g. v0 and v1) with the sandwich estimator.

Both calibrations are bootstrapped on the same resampled events (bootstrap_combine_tagger.py, checked via 'idx' and
'sweightsum_ratio'), so the per-sample difference of a quantity is a bootstrap estimate of the distribution of the
difference between both calibrations. For the calibrated tagging power, <D^2> and effective mistag, the tagging
efficiency and every calibration parameter (p0, p1, ..., deltap0, ...) this script
    - plots the bootstrap distributions of both calibrations together with their nominal results,
    - plots the bootstrap distribution of the difference together with the gaussian predicted from the nominal
      uncertainties and the sandwich correlation (tagging_power_comp_table.py, if available) and a gaussian fit,
    - converts the width of the fit back into a correlation, which can be compared to the sandwich one,
    - computes the correlation of the bootstrap replicas of both calibrations with several estimators and the width of
      the difference distribution each of them implies (replica_correlations, difference_estimators.pdf),
and writes all numbers to <outpath>/bootstrap/<decay>/summary.csv.

If the second calibration was bootstrapped with --compare_run, its results also hold the <D^2> of the first calibration
(compare_DilSq_Cali) and the correlations between both combinations on the same samples. Their bootstrap distributions
are plotted as well and summarised in <outpath>/bootstrap/<decay>/summary_<label of the second calibration>_only.csv.
The estimators of the per-event correlations are compared in <outpath>/bootstrap/<decay>/<column>/estimators.pdf.

The correlation estimators are explained in correlation_estimators.md.
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from os.path import join
import argparse
from matplotlib.patches import Ellipse
# Module in this directory
from correlation_estimators import ESTIMATOR_LABELS, PER_EVENT_ESTIMATORS, REPLICA_ESTIMATORS, gaussian_equivalent, pearson

# Columns stored as fractions in the bootstrap CSVs, converted to percent after reading
PERCENT_COLS = [
    'sweightsum_ratio',
    'TagEff',
    'TagEff_stat',
    'EffMis',
    'EffMis_stat',
    'TagPow',
    'TagPow_stat',
    'TagEff_Cali',
    'TagEff_Cali_stat',
    'EffMis_Cali',
    'EffMis_Cali_stat',
    'EffMis_Cali_calib',
    'TagPow_Cali',
    'TagPow_Cali_stat',
    'TagPow_Cali_calib',
    'DilSq_Cali',
    'DilSq_Cali_stat',
    'DilSq_Cali_calib',
    'compare_DilSq_Cali',
    'compare_DilSq_Cali_stat',
    'compare_DilSq_Cali_calib',
]

# A "spec" describes how a quantity is plotted and how its uncertainty is modelled:
#   'label'  name of the quantity in axis labels (LaTeX allowed)
#   'unit'   LaTeX unit shown in axis labels and legends, '' for dimensionless quantities
#   'fmt'    format spec of the numbers in the legends
#   'unc'    suffix of the uncertainty column (col + unc) whose correlation rho between both calibrations is taken
#            from the sandwich estimator, or fitted from the bootstrap
#   'stat'   suffix of an additional uncertainty column (col + stat) that is treated as 100% correlated between both
#            calibrations, None if there is none
# With u = col + unc and s = col + stat of calibration a and b, the uncertainties are modelled as
#   nominal:     σ_a² = u_a² + s_a²
#   difference:  σ_{b-a}² = u_a² + u_b² - 2ρ u_a u_b + (s_a - s_b)²
# For the calibrated performance quantities, 'unc' is the calibration uncertainty and 'stat' the statistical uncertainty.
# The tagging efficiency has no calibration uncertainty, so its statistical uncertainty is the one whose correlation is
# fitted. Quantities without any uncertainty (the correlations between both combinations) have 'unc' = 'stat' = None.
TAGPOW_SPEC = {'label': 'Calibrated tagging power', 'unit': r'\%', 'fmt': '.3f', 'unc': '_calib', 'stat': '_stat'}
DILSQ_SPEC = {'label': r'Calibrated $\langle D^2\rangle$', 'unit': r'\%', 'fmt': '.3f', 'unc': '_calib', 'stat': '_stat'}
EFFMIS_SPEC = {'label': 'Calibrated effective mistag', 'unit': r'\%', 'fmt': '.3f', 'unc': '_calib', 'stat': '_stat'}
TAGEFF_SPEC = {'label': 'Tagging efficiency', 'unit': r'\%', 'fmt': '.4f', 'unc': '_stat', 'stat': None}

# TagPow_Cali = TagEff_Cali * DilSq_Cali and EffMis_Cali = (1 - sqrt(DilSq_Cali))/2, where TagEff_Cali has no
# calibration uncertainty. The calibration uncertainties of all three are therefore propagated linearly from the one of
# DilSq_Cali, and the sandwich correlation of the tagging power applies to each of them.
TAGPOW_CORRELATION_COLS = ('TagPow_Cali', 'DilSq_Cali', 'EffMis_Cali')

# Calibration parameter columns p0, p1, ... and deltap0, deltap1, ...; groups are ('delta' or None, index)
PARAMETER_PATTERN = re.compile(r'(delta)?p(\d+)')

# Per-event correlations between both combinations (combination_correlations in bootstrap_combine_tagger.py): column of
# the Pearson correlation and the variable it is computed for. The other estimators are stored as '<column>_<estimator>'
PER_EVENT_COLUMNS = {'correlation': '$P(B)$', 'mistag_correlation': 'the mistags'}


def parameter_spec(col):
    """Spec (see TAGPOW_SPEC) of a calibration parameter column such as 'p0' or 'deltap1'.

    The only uncertainty of a parameter is its fit uncertainty, stored in '<col>_stat'. This is the uncertainty the
    sandwich covariance describes, so it is used as 'unc' and there is no fully correlated part ('stat' is None).
    """
    delta, i = PARAMETER_PATTERN.fullmatch(col).groups()
    symbol = rf'\Delta p_{{{i}}}' if delta else rf'p_{{{i}}}'
    return {'label': f'${symbol}$', 'unit': '', 'fmt': '.3f', 'unc': '_stat', 'stat': None}


def compare_specs(labels):
    """Specs (see TAGPOW_SPEC) of the quantities only stored in the bootstrap results of labels[1].

    bootstrap_combine_tagger.py with --compare_run combines a second calibration, assumed to be labels[0], on the same
    samples and stores its <D^2> (compare_DilSq_Cali) and the correlations between both combinations
    (combination_correlations): of P(B) on events tagged by both, the same diluted by the fraction of events tagged by
    only one of them, and of the mistags on events tagged by both. The correlations of P(B) and of the mistags are also
    stored for the other estimators (per_event_estimators), together with the correlation of the signed dilutions of
    all events (allevents_correlation).
    """
    vs = f'{labels[0]} vs {labels[1]}'
    corr = {'unit': '', 'fmt': '.4f', 'unc': None, 'stat': None}
    specs = {
        'compare_DilSq_Cali':    {**DILSQ_SPEC, 'label': rf'{labels[0]} calibrated $\langle D^2\rangle$ ({labels[1]} bootstrap)'},
        'correlation':           {**corr, 'label': f'Correlation of $P(B)$ ({vs})'},
        'diluted_correlation':   {**corr, 'label': f'Diluted correlation of $P(B)$ ({vs})'},
        'mistag_correlation':    {**corr, 'label': f'Correlation of the mistags ({vs})'},
        'allevents_correlation': {**corr, 'label': f'Correlation of the signed dilutions of all events ({vs})'},
    }
    for column, variable in PER_EVENT_COLUMNS.items():
        for name, label in per_event_estimators(labels).items():
            specs[f'{column}_{name}'] = {**corr, 'label': f'{label} of {variable} ({vs})'}
    return specs


def per_event_estimators(labels):
    """Labels of the estimators stored next to the Pearson correlation of each column of PER_EVENT_COLUMNS, keyed by
    their column suffix. 'this' is the bootstrapped calibration labels[1], 'compare' the comparison calibration
    labels[0]."""
    estimators = {name: ESTIMATOR_LABELS[name] for name in PER_EVENT_ESTIMATORS}
    estimators['eta_given_this'] = rf'Correlation ratio $\eta$({labels[0]} | {labels[1]})'
    estimators['eta_given_compare'] = rf'Correlation ratio $\eta$({labels[1]} | {labels[0]})'
    return estimators


def required_columns(col, spec):
    """col and the columns of its uncertainties according to spec"""
    return [col] + [col + suffix for suffix in (spec['unc'], spec['stat']) if suffix]


def axis_unit(spec):
    """Unit suffix ' [$<unit>$]' for an axis label, '' for dimensionless quantities"""
    return rf' [${spec["unit"]}$]' if spec['unit'] else ''


def gaussian(x, mu, sigma):
    """Normalised gaussian probability density with mean mu and width sigma, evaluated at x"""
    return (1/(sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu)/sigma)**2)


def plot_nominal(xplot, mu, sigma, spec, sigma_unc=0, color='r', label='Nominal', corr_string=''):
    """Draw a dashed gaussian with mean mu and width sigma into the current figure.

    Args:
        xplot: x values at which the gaussian is drawn
        mu, sigma: mean and width of the gaussian
        spec: spec of the quantity, its 'unit' and 'fmt' are used to write mu and sigma into the legend
        color: line color
        label: legend prefix, the legend entry reads '<label>: μ=..., σ=...' (+ ', ρ=...' if rho is given)
        corr_string: correlation string shown in the legend, not shown if empty

    Returns:
        Maximum of the drawn curve, used by the callers to set the y range
    """
    fmt = spec['fmt']
    unit = rf'\,{spec["unit"]}' if spec['unit'] else ''
    if sigma_unc > 0:
        label = fr'{label}: $\mu={mu:{fmt}}{unit}$, $\sigma={sigma:{fmt}}{unit} \pm {sigma_unc:{fmt}}{unit}$'
    else:
        label = fr'{label}: $\mu={mu:{fmt}}{unit}$, $\sigma={sigma:{fmt}}{unit}$'
    if corr_string != '':
        label += f', {corr_string}'

    def g_lower(x, mu, sigma, sigma_unc):
        return np.min([gaussian(x, mu, sigma - sigma_unc), gaussian(x, mu, sigma + sigma_unc)], axis=0)

    def g_upper(x, mu, sigma, sigma_unc):
        return gaussian(x, mu, np.clip(np.abs(x-mu), sigma - sigma_unc, sigma + sigma_unc))

    y_plot = gaussian(xplot, mu, sigma)
    plt.plot(xplot, y_plot, color = color, alpha=0.7, linestyle='--', lw=2, label=label)
    if sigma_unc > 0:
        plt.fill_between(xplot, g_lower(xplot, mu, sigma, sigma_unc), g_upper(xplot, mu, sigma, sigma_unc),
                         color=color, alpha=0.2)

    return y_plot.max()


def nominal_sigma(nom, col, spec):
    """Total uncertainty of the nominal value of col: the 'unc' and 'stat' uncertainties of spec added in quadrature.

    nom is the nominal row (idx == -1) of one calibration.
    """
    return np.sqrt(sum(nom[col + suffix]**2 for suffix in (spec['unc'], spec['stat']) if suffix))


def stat_variance(nom_a, nom_b, col, spec):
    """Contribution of the 'stat' uncertainty, treated as 100% correlated, to the variance of nom_b[col] - nom_a[col].

    With a correlation of 1, s_a² + s_b² - 2 s_a s_b = (s_a - s_b)². Returns 0 if spec has no 'stat' uncertainty.
    """
    if spec['stat'] is None:
        return 0.0
    return (nom_a[col + spec['stat']] - nom_b[col + spec['stat']])**2


def difference_sigma(nom_a, nom_b, col, spec, rho):
    """Uncertainty of the nominal difference nom_b[col] - nom_a[col].

    The 'unc' uncertainties u_a, u_b are combined with the correlation rho, the 'stat' uncertainties as fully
    correlated (stat_variance):  σ² = u_a² + u_b² - 2ρ u_a u_b + (s_a - s_b)²
    """
    sig_a, sig_b = nom_a[col + spec['unc']], nom_b[col + spec['unc']]
    return np.sqrt(stat_variance(nom_a, nom_b, col, spec) + sig_a**2 + sig_b**2 - 2*rho*sig_a*sig_b)


def fitted_correlation(nom_a, nom_b, col, spec, sigma_fit, sigma_fit_unc=None):
    """Correlation rho of the 'unc' uncertainties for which difference_sigma would give sigma_fit (its inverse).

    Solves σ_fit² = u_a² + u_b² - 2ρ u_a u_b + (s_a - s_b)² for ρ, i.e. returns the correlation implied by the width of
    the bootstrap difference distribution. The result lies outside [-1, 1] if sigma_fit cannot be reached with the
    nominal uncertainties.

    sigma_fit_unc is the fit uncertainty of sigma_fit (not used yet).
    """
    sig_a, sig_b = nom_a[col + spec['unc']], nom_b[col + spec['unc']]

    if sigma_fit_unc is not None and sigma_fit_unc > 0:
        sigma_rho = sigma_fit*sigma_fit_unc / (sig_a*sig_b)
    else:
        sigma_rho = 0
        


    return (sig_a**2 + sig_b**2 - (sigma_fit**2 - stat_variance(nom_a, nom_b, col, spec))) / (2*sig_a*sig_b), sigma_rho


def replica_correlations(boot_a, boot_b, nom_a, nom_b, col, spec, n_resample, seed=0):
    """Correlation between the bootstrap replicas of col of both calibrations for every estimator of REPLICA_ESTIMATORS.

    Every correlation is converted to its gaussian equivalent rho (correlation_estimators.gaussian_equivalent) and, with
    the standard deviations s_a, s_b of the replicas, to the width of the difference distribution it implies,
        σ² = s_a² + s_b² - 2 rho s_a s_b,
    which for Pearson is exactly the standard deviation of the difference. Like the width of the gaussian fit, σ is
    converted to the correlation of the 'unc' uncertainties (fitted_correlation). The uncertainties are the standard
    deviations over n_resample resamplings of the replicas, i.e. they come from the finite number of bootstrap samples.

    Returns:
        Dictionary {estimator: (rho, rho_unc, sigma, rho_implied, rho_implied_unc)}, rho_implied is the correlation of
        the 'unc' uncertainties implied by sigma
    """
    a, b = boot_a[col].to_numpy(), boot_b[col].to_numpy()
    rng = np.random.default_rng(seed)
    # All replicas, followed by the resamplings
    samples = [np.arange(len(a))] + [rng.integers(0, len(a), len(a)) for _ in range(n_resample)]
    std_a = np.array([np.std(a[i], ddof=1) for i in samples])
    std_b = np.array([np.std(b[i], ddof=1) for i in samples])
    pearson_values = np.array([pearson(a[i], b[i]) for i in samples])

    correlations = {}
    for name, estimator in REPLICA_ESTIMATORS.items():
        rho = gaussian_equivalent(name, np.array([estimator(a[i], b[i]) for i in samples]), pearson_values)
        sigma = np.sqrt(std_a**2 + std_b**2 - 2*rho*std_a*std_b)
        rho_implied, _ = fitted_correlation(nom_a, nom_b, col, spec, sigma)
        correlations[name] = (rho[0], np.std(rho[1:]), sigma[0], rho_implied[0], np.std(rho_implied[1:]))
    return correlations



def sandwich_parameter_name(col, npar):
    """Name of a calibration parameter column (p0, deltap1, ...) in the sandwich results.

    The sandwich results name the npar parameters p0, ..., p{npar-1} as par0, ..., par{npar-1}, followed by
    deltap0, ..., deltap{npar-1} as par{npar}, ..., par{2*npar-1}. E.g. with npar = 2: p1 -> par1, deltap1 -> par3.
    """
    delta, i = PARAMETER_PATTERN.fullmatch(col).groups()
    return f'par{int(i) + npar if delta else int(i)}'


def sandwich_correlation(prefix, col, labels, data_type, tagger='comb'):
    """Correlation between the 'unc' uncertainties of col of both calibrations, estimated with the sandwich estimator.

    Read from the CSV outputs of tagging_power_comp_table.py:
        - TagPow_Cali, DilSq_Cali, EffMis_Cali: 'tagging_power_calib_correlation' from <prefix>_differences.csv
          (see TAGPOW_CORRELATION_COLS)
        - calibration parameters: the entry of <prefix>_parameter_correlations.csv between col of labels[0] and col of
          labels[1]. The number of parameters per calibration, needed by sandwich_parameter_name, is half the number
          of distinct parameters of that calibration since every pk has a deltapk.

    Args:
        prefix: prefix of the CSV files
        col: a column of TAGPOW_CORRELATION_COLS or a calibration parameter column
        labels: labels of both calibrations as used in the sandwich results
        data_type: 'Data' or 'MC', selects the rows of the sandwich results
        tagger: tagger name in the sandwich results, 'comb' is the combined tagger

    Returns:
        The correlation, None for any other column (e.g. TagEff, which does not depend on the calibration)
    """
    if col in TAGPOW_CORRELATION_COLS:
        df = pd.read_csv(prefix + '_differences.csv')
        df = df[(df['data_type'] == data_type) & (df['tagger'] == tagger)]
        return df['tagging_power_calib_correlation'].item()
    if not PARAMETER_PATTERN.fullmatch(col):
        return None

    df = pd.read_csv(prefix + '_parameter_correlations.csv')
    df = df[(df['data_type'] == data_type) & (df['tagger'] == tagger)]
    par = {}
    for label in labels:
        npar = df.loc[df['calibration_i'] == label, 'parameter_i'].nunique() // 2
        par[label] = sandwich_parameter_name(col, npar)
    row = df[(df['calibration_i'] == labels[0]) & (df['parameter_i'] == par[labels[0]]) &
             (df['calibration_j'] == labels[1]) & (df['parameter_j'] == par[labels[1]])]
    return row['correlation'].item()


def fit_gaussian(values, bins):
    """Fit a normalised gaussian to the density histogram of values with the given bins.

    The fit starts from the mean and standard deviation of values, sigma is constrained to be non-negative. No bin
    uncertainties are passed to curve_fit, so pcov is scaled by the residual scatter of the fit.

    Returns:
        popt: fitted (mu, sigma)
        pcov: covariance matrix of popt
    """
    counts, bin_edges = np.histogram(values, bins=bins, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    popt, pcov = curve_fit(gaussian, bin_centers, counts,
                        p0=[np.mean(values),
                        np.std(values)],
                        bounds=([-np.inf, 0], [np.inf, np.inf]))
    return popt, pcov

def get_nice_bins(min_val, max_val, n_bins=50):
    '''
        Get a nice binning for a histogram between min_val and max_val with roughly n_bins bins,
        but with nice bin widths.
    '''
    raw_width = (max_val - min_val) / n_bins
    bin_width = 10 ** np.floor(np.log10(raw_width))
    bin_width *= min([1, 1.5, 2, 2.5, 3, 4, 5, 10], key=lambda x: abs(x * bin_width - raw_width))

    bins = np.arange(
        np.floor(min_val / bin_width) * bin_width,
        np.ceil(max_val / bin_width) * bin_width + bin_width * 0.5,
        bin_width
    )
    return bins, bin_width


def distributions_overlap(a, b):
    """Whether the value ranges of the bootstrap samples a and b overlap"""
    return a.min() <= b.max() and b.min() <= a.max()


def plot_distributions(boot_a, boot_b, nom_a, nom_b, col, spec, labels, outfile):
    """Plot the bootstrap distributions of col for both calibrations and save the figure to outfile.

    Each distribution is drawn together with a gaussian of its nominal value and total uncertainty (nominal_sigma).
    boot_a, boot_b are the bootstrap samples (idx >= 0) and nom_a, nom_b the nominal rows (idx == -1) of the
    calibrations labelled labels[0] and labels[1].

    If both distributions do not overlap (e.g. the tagging efficiency, ~100% for v1 but ~85% for v0), common bins would
    squeeze each of them into a single bin, so each calibration is drawn in its own panel with its own bins.
    """
    calibrations = list(zip((boot_a, boot_b), (nom_a, nom_b), labels, ('C0', 'C1'), ('b', 'orange')))
    panels = [calibrations] if distributions_overlap(boot_a[col], boot_b[col]) else [[c] for c in calibrations]

    width, height = plt.rcParams['figure.figsize']
    fig, axes = plt.subplots(1, len(panels), figsize=(width*len(panels), height), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        plt.sca(ax)  # plot_nominal draws into the current axes
        min_val = min(boot[col].min() for boot, *_ in panel)
        max_val = max(boot[col].max() for boot, *_ in panel)
        bins, bin_width = get_nice_bins(min_val, max_val, n_bins=50)
        xplot = np.linspace(min_val, max_val, 100)

        max_y = 0
        for boot, nom, label, hist_color, nominal_color in panel:
            values, _, _  = plt.hist(boot[col], bins=bins, alpha=0.5, color=hist_color, label=f'{label} bootstrap', density=True)
            max_curve = plot_nominal(xplot, nom[col], nominal_sigma(nom, col, spec), spec, color=nominal_color, label=f'{label} nominal')
            max_y = max(max_y, values.max(), max_curve)
        plt.xlabel(spec['label'] + axis_unit(spec))
        plt.ylabel(f'Density per {bin_width:.3g}')
        plt.ylim(0, max_y*1.4)
        ax.ticklabel_format(axis='x', useOffset=False)  # narrow distributions close to 100% would get an offset
        plt.legend()

    if len(panels) > 1:
        fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)
    print(f"Saved {col} distribution plot to: {outfile}")


def plot_single(boot, nom, col, spec, outfile):
    """Plot the bootstrap distribution of col, which is only stored for one calibration, and save it to outfile.

    The distribution is drawn together with a gaussian fit and the nominal value nom[col]: a gaussian with its nominal
    uncertainty (nominal_sigma) if spec has one, otherwise a vertical line. boot are the bootstrap samples (idx >= 0)
    and nom the nominal row (idx == -1).

    Returns:
        mu_fit, sigma_fit, sigma_fit_unc: fitted mean and width, and the fit uncertainty of the width
    """
    bins, bin_width = get_nice_bins(boot[col].min(), boot[col].max(), n_bins=50)
    xplot = np.linspace(bins[0], bins[-1], 200)
    (mu_fit, sigma_fit), pcov = fit_gaussian(boot[col], bins)
    sigma_fit_unc = pcov[1, 1]**0.5

    plt.figure()
    values, _, _ = plt.hist(boot[col], bins=bins, alpha=0.5, label='bootstrap', density=True, color='gray')
    max_y = values.max()
    if spec['unc']:
        max_y = max(max_y, plot_nominal(xplot, nom[col], nominal_sigma(nom, col, spec), spec, color='blue', label='nominal'))
    else:
        unit = rf'\,{spec["unit"]}' if spec['unit'] else ''
        plt.axvline(nom[col], color='blue', alpha=0.7, linestyle='--', lw=2, label=fr'nominal: ${nom[col]:{spec["fmt"]}}{unit}$')
    max_y = max(max_y, plot_nominal(xplot, mu_fit, sigma_fit, spec, sigma_unc=sigma_fit_unc, color='orange', label='best fit'))

    plt.xlabel(spec['label'] + axis_unit(spec))
    plt.ylabel(f'Density per {bin_width:.3g}')
    plt.ylim(0, max_y*1.4)

    plt.legend()
    plt.savefig(outfile)
    plt.close()
    print(f"Saved {col} distribution plot to: {outfile}")

    return mu_fit, sigma_fit, sigma_fit_unc

def plot_scatter(boot_a, boot_b, nom_a, nom_b, col, spec, labels, outfile):
    """Plot the bootstrap scatter of col for both calibrations and save the figure to outfile.

    Each distribution is drawn together with a gaussian of its nominal value and total uncertainty (nominal_sigma).
    boot_a, boot_b are the bootstrap samples (idx >= 0) and nom_a, nom_b the nominal rows (idx == -1) of the
    calibrations labelled labels[0] and labels[1].
    """
    min_val = min(boot_a[col].min(), boot_b[col].min())
    max_val = max(boot_a[col].max(), boot_b[col].max())
    plt.figure()
    ax = plt.gca()

    plt.scatter(boot_a[col], boot_b[col], alpha=0.5, label='bootstrap', color='gray', s=5)
    plt.errorbar(nom_a[col], nom_b[col],
                 xerr=nominal_sigma(nom_a, col, spec), yerr=nominal_sigma(nom_b, col, spec),
                 fmt='o', color='blue', label='nominal', capsize=3, alpha=0.7)

    # ellipse = Ellipse((nom_a[col], nom_b[col]), width=2*nominal_sigma(nom_a, col, spec), height=2*nominal_sigma(nom_b, col, spec),
    #                   edgecolor='blue', facecolor='none', linestyle='--', lw=2, label='1σ ellipse')
    # plt.plot(nom_a[col], nom_b[col], 'o', color='red', label='nominal')
    # ax.add_patch(ellipse)
    
    plt.xlabel(f'{labels[0]} {spec["label"]}' + axis_unit(spec))
    plt.ylabel(f'{labels[1]} {spec["label"]}' + axis_unit(spec))
    # Common axis ranges, unless the distributions are too far apart (see plot_distributions), then each axis is
    # scaled to its own calibration
    if distributions_overlap(boot_a[col], boot_b[col]):
        plt.xlim(min_val*0.95, max_val*1.05)
        plt.ylim(min_val*0.95, max_val*1.05)
    plt.ticklabel_format(useOffset=False)

    plt.legend()
    plt.savefig(outfile)
    plt.close()
    print(f"Saved {col} scatter plot to: {outfile}")


def plot_difference(diff, bins, bin_width, sandwich, fit, spec, labels, outfile, estimators=None):
    """Plot the bootstrap distribution of the per-sample difference diff (labels[1] - labels[0]) and save it to outfile.

    The distribution is compared to two gaussians:
        sandwich: (mu, sigma, rho) of the nominal difference with the uncertainty from difference_sigma for the
                  sandwich correlation, None if there is no sandwich estimate (not drawn)
        fit: (mu, sigma, sigma_unc, rho, rho_unc) of a gaussian fit to diff with the correlation implied by its width
             (fitted_correlation)
    and, if estimators (replica_correlations) are given, to a gaussian for every estimator with the mean of diff and the
    width implied by its correlation of the replicas, labelled with the correlation of the 'unc' uncertainties this width
    corresponds to. bins are the histogram bins, the gaussians are drawn over the same range.
    """
    xplot = np.linspace(bins[0], bins[-1], 100)

    plt.figure()
    values, _, _  = plt.hist(diff, bins=bins, alpha=0.5, label='bootstrap', density=True, color='gray')
    max_y = values.max()
    if sandwich is not None:
        mu, sigma, rho = sandwich
        corr_string = rf'$\rho={rho:.2f}$' if rho is not None else ''
        max_y = max(max_y, plot_nominal(xplot, mu, sigma, spec, color='blue', label='sandwich', corr_string=corr_string))
    mu, sigma, sigma_unc, rho, rho_unc = fit
    corr_string = rf'$\rho={rho:.2f}\pm{rho_unc:.2f}$' if rho is not None else ''
    max_y = max(max_y, plot_nominal(xplot, mu, sigma, sigma_unc=sigma_unc, spec=spec, color='orange', label='best fit', corr_string=corr_string))
    if estimators is not None:
        for (name, (_, _, sigma, rho, rho_unc)), color in zip(estimators.items(), ['C2', 'C3', 'C4', 'C5', 'C6']):
            corr_string = rf'$\rho={rho:.3f}\pm{rho_unc:.3f}$'
            max_y = max(max_y, plot_nominal(xplot, np.mean(diff), sigma, spec, color=color, label=ESTIMATOR_LABELS[name], corr_string=corr_string))

    plt.xlabel(f'{spec["label"]} difference ({labels[1]} $-$ {labels[0]})' + axis_unit(spec))
    plt.ylabel(f'Density per {bin_width:.3g}')
    if estimators is None:
        plt.ylim(0, max_y*1.5)
        plt.legend()
    else:
        plt.ylim(0, max_y*2.5)
        plt.legend(fontsize='x-small')
    plt.savefig(outfile)
    plt.close()
    print(f"Saved difference plot to: {outfile}")


def plot_per_event_estimators(boot, nom, column, labels, outfile):
    """Compare the estimators of the per-event correlation column of PER_EVENT_COLUMNS and save the plot to outfile.

    For every estimator, the filled marker is its gaussian equivalent (correlation_estimators.gaussian_equivalent) on the
    full sample with the standard deviation over the bootstrap samples as error bar, the open marker the estimator itself.
    For bivariate normal data all filled markers agree with the Pearson correlation (dashed line). All estimators are
    computed on the same events, so their differences to Pearson are much more precise than the error bars. The
    difference and its standard deviation over the bootstrap samples are written next to each estimator. For P(B), the
    diluted correlation and the correlation of the signed dilutions of all events are added at the bottom.
    boot are the bootstrap samples (idx >= 0) and nom the nominal row (idx == -1) of labels[1].
    """
    # (column, estimator, label) of every row
    rows = [(column, 'pearson', ESTIMATOR_LABELS['pearson'])]
    rows += [(f'{column}_{name}', name, label) for name, label in per_event_estimators(labels).items()]
    if column == 'correlation':
        rows += [('diluted_correlation', 'pearson', 'Diluted correlation'),
                 ('allevents_correlation', 'pearson', 'Signed dilutions of all events')]
    rows = [row for row in rows if row[0] in boot.columns]

    fig, ax = plt.subplots(figsize=(8, 0.45*len(rows) + 1.5))
    for y, (col, estimator, label) in enumerate(rows):
        boot_equivalent = np.asarray(gaussian_equivalent(estimator, boot[col].to_numpy(), boot[column].to_numpy()))
        nom_equivalent = gaussian_equivalent(estimator, nom[col], nom[column])
        ax.errorbar(nom_equivalent, y, xerr=np.std(boot_equivalent), fmt='o', color='C0', capsize=3,
                    label='gaussian equivalent' if y == 0 else None)
        ax.plot(nom[col], y, 'o', mfc='none', color='C0', label='estimator value' if y == 0 else None)
        diff_std = np.std(boot_equivalent - boot[column].to_numpy())
        ax.text(1.02, y, rf'${nom_equivalent - nom[column]:+.4f} \pm {diff_std:.4f}$', transform=ax.get_yaxis_transform(),
                va='center', fontsize='small')
    ax.text(1.02, 1.01, 'difference to Pearson', transform=ax.transAxes, va='bottom', fontsize='small')
    ax.axvline(nom[column], color='gray', linestyle='--', label='Pearson correlation')
    ax.set_yticks(range(len(rows)), [label for _, _, label in rows])
    ax.invert_yaxis()
    ax.set_xlabel(f'Correlation of {PER_EVENT_COLUMNS[column]} ({labels[0]} vs {labels[1]})')
    ax.legend(fontsize='small')
    fig.savefig(outfile, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {column} estimator comparison to: {outfile}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot bootstrap results of the tagging power and calibration parameters of two calibrations', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--outpath', type=str, default='/ceph/users/togasa/FlavourTagging/v1_tuples/comparisons/tagging_power_diff/V0_vs_V1/', help='Base output path, the results are saved to <outpath>/bootstrap/<decay>/')
    parser.add_argument('--path_v0', type=str, default='/ceph/users/togasa/FlavourTagging/v1_tuples/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v0/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/bootstrap/bootstrap_results.csv', help='Path to v0 bootstrap results CSV')
    parser.add_argument('--path_v1', type=str, default='/ceph/users/togasa/FlavourTagging/v1_tuples/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v1/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/bootstrap/bootstrap_results.csv', help='Path to v1 bootstrap results CSV')
    parser.add_argument('--sandwich_prefix', type=str, default=None, help='Prefix of the CSV outputs of tagging_power_comp_table.py (<prefix>_differences.csv, <prefix>_parameter_correlations.csv), defaults to <outpath>/<decay>_sandwich_corr')
    parser.add_argument('--labels', type=str, nargs=2, default=['v0', 'v1'], help='Labels of the two calibrations, must match the labels of the sandwich results')
    parser.add_argument('--data_type', type=str, default='Data', choices=['Data', 'MC'], help='Data type of the sandwich results to compare to')
    parser.add_argument('--decay', type=str, default='Bd2JpsiKst', help='Decay channel, used for the output directory and the default sandwich results')
    parser.add_argument('--n_resample', type=int, default=200, help='Number of resamplings of the bootstrap replicas for the uncertainties of the correlation estimators')
    args = parser.parse_args()

    labels = args.labels
    sandwich_prefix = args.sandwich_prefix or join(args.outpath, f'{args.decay}_sandwich_corr')
    outdir = join(args.outpath, 'bootstrap', args.decay)

    dfs = []
    for label, path in zip(labels, (args.path_v0, args.path_v1)):
        print(f"Reading {label} bootstrap results from: {path}")
        df = pd.read_csv(path)
        # remove all spaces from the column names
        df.columns = df.columns.str.replace(' ', '')
        # The compare_ columns are only stored for the second calibration
        for col in PERCENT_COLS:
            if col in df.columns:
                df[col] = df[col] * 100
        dfs.append(df)
    df_a, df_b = dfs

    # The difference is taken sample by sample, so both bootstraps have to resample the same events
    if not (np.array_equal(df_a['idx'], df_b['idx']) and np.allclose(df_a['sweightsum_ratio'], df_b['sweightsum_ratio'])):
        raise ValueError("The bootstrap samples of both calibrations do not match")

    # idx -1 is the nominal result on the full sample
    nom_a, nom_b = (df.set_index('idx').loc[-1] for df in dfs)
    boot_a, boot_b = (df[df['idx'] >= 0].reset_index(drop=True) for df in dfs)

    quantities = {'TagPow_Cali': TAGPOW_SPEC, 'DilSq_Cali': DILSQ_SPEC, 'EffMis_Cali': EFFMIS_SPEC, 'TagEff': TAGEFF_SPEC}
    quantities.update({col: parameter_spec(col) for col in df_a.columns
                       if PARAMETER_PATTERN.fullmatch(col) and col in df_b.columns})
    for col, spec in list(quantities.items()):
        missing = [c for c in required_columns(col, spec) if c not in df_a.columns or c not in df_b.columns]
        if missing:
            print(f"Skipping {col}, missing columns in the bootstrap results: {missing}")
            del quantities[col]

    # Three correlations are compared for each quantity:
    #   rho_sandwich   correlation of the 'unc' uncertainties from the sandwich estimator, None if there is none
    #   rho_fit        correlation of the 'unc' uncertainties implied by the width of the bootstrap difference
    #   rho_bootstrap  correlation of the bootstrap values themselves, including the fully correlated 'stat' part
    # rho_bootstrap is also computed with the other estimators of REPLICA_ESTIMATORS and converted to the correlation of
    # the 'unc' uncertainties like rho_fit (replica_correlations)
    summary = []
    for col, spec in quantities.items():
        rho_sandwich = sandwich_correlation(sandwich_prefix, col, labels, args.data_type)
        mu_sandwich = nom_b[col] - nom_a[col]
        if rho_sandwich is None:
            sigma_sandwich, rho_sandwich, sandwich = np.nan, np.nan, None
        else:
            sigma_sandwich = difference_sigma(nom_a, nom_b, col, spec, rho_sandwich)
            sandwich = (mu_sandwich, sigma_sandwich, rho_sandwich)

        diff = boot_b[col] - boot_a[col]
        bins, bin_width = get_nice_bins(diff.min(), diff.max(), n_bins=50)
        (mu_fit, sigma_fit), pcov = fit_gaussian(diff, bins)
        sigmafit_unc = pcov[1, 1]**0.5
        rho_bootstrap = np.corrcoef(boot_a[col], boot_b[col])[0, 1]

        rho_fit, rho_unc = fitted_correlation(nom_a, nom_b, col, spec, sigma_fit, sigmafit_unc)
        estimators = replica_correlations(boot_a, boot_b, nom_a, nom_b, col, spec, args.n_resample)

        col_dir = join(outdir, col)
        os.makedirs(col_dir, exist_ok=True)
        plot_distributions(boot_a, boot_b, nom_a, nom_b, col, spec, labels, join(col_dir, 'distribution.pdf'))
        plot_scatter(boot_a, boot_b, nom_a, nom_b, col, spec, labels, join(col_dir, 'scatter.pdf'))
        plot_difference(diff, bins, bin_width, sandwich, (mu_fit, sigma_fit, sigmafit_unc, rho_fit, rho_unc),
                        spec, labels, join(col_dir, 'difference.pdf'))
        plot_difference(diff, bins, bin_width, sandwich, (mu_fit, sigma_fit, sigmafit_unc, rho_fit, rho_unc),
                        spec, labels, join(col_dir, 'difference_estimators.pdf'), estimators=estimators)

        print(f"{col} correlation: best fit {rho_fit:.3f} ± {rho_unc:.3f}, sandwich {rho_sandwich:.3f}, bootstrap samples {rho_bootstrap:.3f}")
        print(f"{col} bootstrap samples (implied 'unc' correlation): " +
              ', '.join(f"{name} {rho:.3f} ± {unc:.3f} ({implied:.3f} ± {implied_unc:.3f})"
                        for name, (rho, unc, _, implied, implied_unc) in estimators.items()))

        summary.append({
            'quantity':                col,
            'unit':                    '%' if col in PERCENT_COLS else '',
            f'{labels[0]}_nominal':    nom_a[col],
            f'{labels[0]}_unc':        nominal_sigma(nom_a, col, spec),
            f'{labels[1]}_nominal':    nom_b[col],
            f'{labels[1]}_unc':        nominal_sigma(nom_b, col, spec),
            'sandwich_mu':             mu_sandwich,
            'sandwich_sigma':          sigma_sandwich,
            'sandwich_rho':            rho_sandwich,
            'fit_mu':                  mu_fit,
            'fit_sigma':               sigma_fit,
            'sigma_fit_unc':           sigmafit_unc,
            'fit_rho':                 rho_fit,
            'bootstrap_rho':           rho_bootstrap,
        })
        for name, (rho, unc, _, implied, implied_unc) in estimators.items():
            summary[-1].update({f'bootstrap_rho_{name}':     rho,
                                f'bootstrap_rho_{name}_unc': unc,
                                f'implied_rho_{name}':       implied,
                                f'implied_rho_{name}_unc':   implied_unc})

    summary_path = join(outdir, 'summary.csv')
    pd.DataFrame(summary).to_csv(summary_path, index=False, float_format='%.6g')
    print(f"Saved summary to: {summary_path}")

    # Quantities only stored for labels[1] (bootstrap_combine_tagger.py with --compare_run), see compare_specs
    single_quantities = {col: spec for col, spec in compare_specs(labels).items()
                         if all(c in df_b.columns for c in required_columns(col, spec))}
    if not single_quantities:
        print(f"No comparison quantities in the {labels[1]} bootstrap results")

    # compare_DilSq_Cali is the <D^2> of labels[0] on the same samples, so it has to agree with its own bootstrap
    if 'compare_DilSq_Cali' in single_quantities and 'DilSq_Cali' in df_a.columns:
        max_dev = np.abs(df_b['compare_DilSq_Cali'] - df_a['DilSq_Cali']).max()
        print(f"Max. deviation of compare_DilSq_Cali ({labels[1]}) from DilSq_Cali ({labels[0]}): {max_dev:.3g} %")
        if not np.allclose(df_b['compare_DilSq_Cali'], df_a['DilSq_Cali']):
            print(f"WARNING: compare_DilSq_Cali of {labels[1]} does not match DilSq_Cali of {labels[0]}, "
                  f"was {labels[0]} the comparison calibration of the {labels[1]} bootstrap?")

    single_summary = []
    for col, spec in single_quantities.items():
        col_dir = join(outdir, col)
        os.makedirs(col_dir, exist_ok=True)
        mu_fit, sigma_fit, sigma_fit_unc = plot_single(boot_b, nom_b, col, spec, join(col_dir, 'distribution.pdf'))

        single_summary.append({
            'quantity':        col,
            'unit':            '%' if col in PERCENT_COLS else '',
            'nominal':         nom_b[col],
            'nominal_unc':     nominal_sigma(nom_b, col, spec) if spec['unc'] else np.nan,
            'bootstrap_mean':  boot_b[col].mean(),
            'bootstrap_std':   boot_b[col].std(),
            'fit_mu':          mu_fit,
            'fit_sigma':       sigma_fit,
            'sigma_fit_unc':   sigma_fit_unc,
        })

    if single_summary:
        single_summary_path = join(outdir, f'summary_{labels[1]}_only.csv')
        pd.DataFrame(single_summary).to_csv(single_summary_path, index=False, float_format='%.6g')
        print(f"Saved summary of the {labels[1]} only quantities to: {single_summary_path}")

    # Comparison of the estimators of the per-event correlations, only stored by newer runs of bootstrap_combine_tagger.py
    for column in PER_EVENT_COLUMNS:
        if any(f'{column}_{name}' in single_quantities for name in per_event_estimators(labels)):
            plot_per_event_estimators(boot_b, nom_b, column, labels, join(outdir, column, 'estimators.pdf'))


'''
Command library


#Bd2JpsiKst v0 vs v1 (sandwich results from the "Bd2JpsiKst combination v0 vs v1 comparison" in tagging_power_comp_table.py):
mkdir -p /ceph/users/togasa/FlavourTagging/v1_tuples/comparisons/tagging_power_diff/V0_vs_V1/bootstrap/Bd2JpsiKst && \
python scripts/bootstrap_callibration/bootstrap_results.py \
--decay Bd2JpsiKst \
--path_v0 /ceph/users/togasa/FlavourTagging/v1_tuples/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v0/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/bootstrap/_bootstrap_results.csv \
--path_v1 /ceph/users/togasa/FlavourTagging/v1_tuples/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v1/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/bootstrap/_bootstrap_results.csv \
&> /ceph/users/togasa/FlavourTagging/v1_tuples/comparisons/tagging_power_diff/V0_vs_V1/bootstrap/Bd2JpsiKst/log.log

#Bs2DsPi v0 vs v1 (sandwich results from the "Bs2DsPi combination v0 vs v1 comparison" in tagging_power_comp_table.py):
mkdir -p /ceph/users/togasa/FlavourTagging/v1_tuples/comparisons/tagging_power_diff/V0_vs_V1/bootstrap/Bs2DsPi && \
python scripts/bootstrap_callibration/bootstrap_results.py \
--decay Bs2DsPi \
--path_v0 /ceph/users/togasa/FlavourTagging/v1_tuples/Data/savedModels/Bs2DsPi/combinations/Run3/Run3v0/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSKaon_OSKaon_OSMuon_OSElectron/bootstrap/_bootstrap_results.csv \
--path_v1 /ceph/users/togasa/FlavourTagging/v1_tuples/Data/savedModels/Bs2DsPi/combinations/Run3/Run3v1/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSKaon_OSKaon_OSMuon_OSElectron/bootstrap/_bootstrap_results.csv \
&> /ceph/users/togasa/FlavourTagging/v1_tuples/comparisons/tagging_power_diff/V0_vs_V1/bootstrap/Bs2DsPi/log.log

'''
