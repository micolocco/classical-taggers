
import uproot 
import pandas as pd
import numpy as np
import argparse
import os
from contextlib import redirect_stdout
from io import StringIO

import lhcb_ftcalib as ft


# Starting covariance matrix in the delta base of both taggers, shape (dim1 + dim2, dim1 + dim2).
# Parameter order: [p_0..p_{n-1}, dp_0..dp_{n-1}] of tagger 1, followed by the same for tagger 2.
# None falls back to the sandwich estimate, i.e. reproduces sandwich_correlation.py exactly.
COV_DELTA_BASE = np.array([
    np.array([ 2.78590514e-06, -4.83631667e-07, -4.87951167e-08, -1.44708743e-08,  2.39636781e-06, -1.21715527e-06, -3.56836581e-08, -2.88851425e-07]),
    np.array([-4.83631667e-07,  5.76707619e-04, -5.31756797e-09, -1.48473648e-05,  9.33212307e-07,  2.73742162e-04, -1.42821294e-07,  5.03588724e-07]),
    np.array([-4.87951167e-08, -5.31756797e-09,  6.39421094e-06, -3.50444326e-06, -3.57080145e-08, -2.83090939e-07,  5.49718875e-06, -5.04012470e-06]),
    np.array([-1.44708743e-08, -1.48473648e-05, -3.50444326e-06,  1.38033215e-03, -1.44313328e-07,  4.50089851e-07,  4.32254156e-07,  6.67485822e-04]),
    np.array([ 0.39636781e-06,  9.33212307e-07, -3.57080145e-08, -1.44313328e-07,  2.43346557e-06, -1.75415076e-07, -3.72933429e-08, -4.01919600e-07]),
    np.array([ 0.21715527e-06,  2.73742162e-04, -2.83090939e-07,  4.50089851e-07, -1.75415076e-07,  5.27221640e-04, -4.06689627e-07,  7.49917493e-06]),
    np.array([ 0.56836581e-08, -1.42821294e-07,  5.49718875e-06,  4.32254156e-07, -3.72933429e-08, -4.06689627e-07,  5.56171711e-06, -2.61486705e-06]),
    np.array([ 0.88851425e-07,  5.03588724e-07, -5.04012470e-06,  6.67485822e-04, -4.01919600e-07,  7.49917493e-06, -2.61486705e-06,  1.27483940e-03]),
])


p0v0 = np.sqrt(2.78590514e-06)
p1v0 = np.sqrt(5.76707619e-04)
dp0v0 = np.sqrt(6.39421094e-06)
dp1v0 = np.sqrt(1.38033215e-03)

p0v1 = np.sqrt(2.43346557e-06)
p1v1 = np.sqrt(5.27221640e-04)
dp0v1 = np.sqrt(5.56171711e-06)
dp1v1 = np.sqrt(1.27483940e-03)

# rp0  = .392
# rp1  = .384 
# rdp0 = .411
# rdp1 = .360


rp0  = .118
rp1  = .198 
rdp0 = .446
rdp1 = .440

COV_DELTA_BASE = np.array([
    np.array([ 2.78590514e-06, -4.83631667e-07, -4.87951167e-08, -1.44708743e-08,   p0v0*p0v1*rp0,  0.000000000000,  0.000000000000,  0.000000000000,]),
    np.array([-4.83631667e-07,  5.76707619e-04, -5.31756797e-09, -1.48473648e-05,  0.000000000000,   p1v0*p1v1*rp1,  0.000000000000,  0.000000000000,]),
    np.array([-4.87951167e-08, -5.31756797e-09,  6.39421094e-06, -3.50444326e-06,  0.000000000000,  0.000000000000,dp0v0*dp0v1*rdp0,  0.000000000000,]),
    np.array([-1.44708743e-08, -1.48473648e-05, -3.50444326e-06,  1.38033215e-03,  0.000000000000,  0.000000000000,  0.000000000000,dp1v0*dp1v1*rdp1,]),
    np.array([  p0v0*p0v1*rp0,  0.000000000000,  0.000000000000,  0.000000000000,  2.43346557e-06, -1.75415076e-07, -3.72933429e-08, -4.01919600e-07]),
    np.array([ 0.000000000000,   p1v0*p1v1*rp1,  0.000000000000,  0.000000000000, -1.75415076e-07,  5.27221640e-04, -4.06689627e-07,  7.49917493e-06]),
    np.array([ 0.000000000000,  0.000000000000,dp0v0*dp0v1*rdp0,  0.000000000000, -3.72933429e-08, -4.06689627e-07,  5.56171711e-06, -2.61486705e-06]),
    np.array([ 0.000000000000,  0.000000000000,  0.000000000000,dp1v0*dp1v1*rdp1, -4.01919600e-07,  7.49917493e-06, -2.61486705e-06,  1.27483940e-03]),
])


# COV_DELTA_BASE = np.array([
#     np.array([+1.000, -0.012, -0.012, -0.000,  0.000,  0.000,  0.000,  0.000]),
#     np.array([-0.012, +1.000, -0.000, -0.017,  0.000,  0.000,  0.000,  0.000]),
#     np.array([-0.012, -0.000, +1.000, -0.037,  0.000,  0.000,  0.000,  0.000]),
#     np.array([-0.000, -0.017, -0.037, +1.000,  0.000,  0.000,  0.000,  0.000]),
#     np.array([ 0.000,  0.000,  0.000,  0.000, +1.000, -0.005, -0.010, -0.007]),
#     np.array([ 0.000,  0.000,  0.000,  0.000, -0.005, +1.000, -0.008, +0.009]),
#     np.array([ 0.000,  0.000,  0.000,  0.000, -0.010, -0.008, +1.000, -0.031]),
#     np.array([ 0.000,  0.000,  0.000,  0.000, -0.007, +0.009, -0.031, +1.000]),
# ])


# Example for two linear calibrations (npar = 2 -> 4 delta parameters per tagger):
# sig  = np.array([1e-3, 1e-2, 2e-3, 2e-2,   1e-3, 1e-2, 2e-3, 2e-2])
# corr = np.eye(8)
# corr[0, 4] = corr[4, 0] = 0.9   # p0 of tagger 1 vs p0 of tagger 2
# COV_DELTA_BASE = corr * np.outer(sig, sig)


#After Tuple migration
# def load_dataframes(root_paths, labels, base_vars, taggers):
#     df = None

#     for path, label in zip(root_paths, labels):
#         if 'V0' in label:
#             vars = ['B_v0_' + tagger + '_TAGETA' for tagger in taggers] + ['B_v0_' + tagger + '_TAGDEC' for tagger in taggers]
#         else:
#             vars = [tagger + '_Eta' for tagger in taggers] + [tagger + '_TagDec' for tagger in taggers] + [tagger + '_TAGETA' for tagger in taggers]


#         with uproot.open(path) as f:
#             _df = f[cfg.tree].arrays(base_vars + vars, library="pd")
#             _df["label"] = label

#         if 'V0' in label:
#             rename_dict = {f'B_v0_{tagger}_TAGETA': f'{tagger}_Eta' for tagger in taggers}
#             rename_dict.update({f'B_v0_{tagger}_TAGDEC': f'{tagger}_TagDec' for tagger in taggers})
#             _df.rename(columns=rename_dict, inplace=True)

#         if 'index' in _df.columns:
#             _df.drop(columns=['index'], inplace=True)

#         if df is None:
#             df = _df
#         else:
#             df = pd.concat([df, _df], ignore_index=True).reset_index(drop=True)
#     return df



def load_dataframes(root_paths, labels, base_vars, taggers):
    df = None

    for path, label in zip(root_paths, labels):
        if 'V0' in label:
            vars = ['B_Run2_' + tagger + '_Omega' for tagger in taggers] + ['B_Run2_' + tagger + '_Dec' for tagger in taggers]
        else:
            vars = [tagger + '_Eta' for tagger in taggers] + [tagger + '_TagDec' for tagger in taggers] + [tagger + '_OMEGA' for tagger in taggers]


        with uproot.open(path) as f:
            _df = f[cfg.tree].arrays(base_vars + vars, library="pd")
            _df["label"] = label

        if 'V0' in label:
            rename_dict = {f'B_Run2_{tagger}_Omega': f'{tagger}_Eta' for tagger in taggers}
            rename_dict.update({f'B_Run2_{tagger}_Dec': f'{tagger}_TagDec' for tagger in taggers})
            _df.rename(columns=rename_dict, inplace=True)

        if 'index' in _df.columns:
            _df.drop(columns=['index'], inplace=True)

        if df is None:
            df = _df
        else:
            df = pd.concat([df, _df], ignore_index=True).reset_index(drop=True)
    return df


def hessian(tagger, squared_weight = False):
    """ Likelihood hessian """

    func = tagger.func
    # params = np.asarray([tagger.minimizer.values[n] for n in tagger.minimizer.parameters], dtype=np.float64)    
    params = np.asarray(tagger.minimizer.values, dtype=np.float64)

    # params = tagger.stats.params.params_delta
    data = tagger.stats._tagdata

    dilution = 0.5 * (1.0 - np.abs(data.Amix))

    dim      = func.total_npar

    # Compute likelihood terms
    if func.delta_split:
        omega_given = func.eval(params, data.eta,      data.prod_flav)
        omega_oscil = func.eval(params, data.eta, -1 * data.prod_flav)
    else:
        omega_given = func.eval(params, data.eta,      data.prod_flav)
        omega_oscil = omega_given


    Pi = (1.0 - omega_given) * (1.0 - dilution) + omega_oscil * dilution

    hesse = np.zeros((dim, dim))

    domega_given = func.gradient(params, data.eta,      data.prod_flav)  # Dispatches to gradient_split or gradient_averaged
    domega_oscil = func.gradient(params, data.eta, -1 * data.prod_flav)



    for i in range(dim):
        dPi = -domega_given[i] * (1.0 - dilution) + domega_oscil[i] * dilution

        for j in range(dim):
            dPj = -domega_given[j] * (1.0 - dilution) + domega_oscil[j] * dilution

            vals = np.zeros_like(data.eta)
            vals[data.correct_tags] = dPi[data.correct_tags] * dPj[data.correct_tags] / Pi[data.correct_tags]**2
            vals[data.wrong_tags]   = dPi[data.wrong_tags] * dPj[data.wrong_tags] / (1.0 - Pi[data.wrong_tags])**2

            if squared_weight:
                hesse[i][j] = np.sum(data.weight**2 * vals)
            else:
                hesse[i][j] = np.sum(data.weight * vals)
    return hesse


def corrected_1Tagger_covariance(tagger):
    A = hessian(tagger, squared_weight = False)

    B = hessian(tagger, squared_weight = True)

    Ainv = np.linalg.inv(A)

    cov = Ainv @ B @ Ainv

    corr = np.zeros_like(cov)
    for i in range(cov.shape[0]):
        for j in range(cov.shape[1]):
            corr[i][j] = cov[i][j] / np.sqrt(cov[i][i] * cov[j][j])

    


    print("\n\n\n\n\n Tagger starts", flush = True)
    print("\n\n A starts", flush = True)
    print(A)
    print("\n\n B starts", flush = True)
    print(B)
    print("\n\n Ainv starts", flush = True)
    print(Ainv)
    print("\n\n cov starts", flush = True)
    print(cov)
    print("\n\n corr starts", flush = True)
    print(corr)

    print("\n\n Dilution squared starts", flush = True)
    print(tagger.stats.dilution_squared(calibrated = True))
    print(tagger.stats.dilution_squared(calibrated = False))
    print("Tagger ends \n\n\n\n\n ", flush = True)


def get_score_vector(tagger):

    func = tagger.func
    params = np.asarray(tagger.minimizer.values, dtype=np.float64)
    data = tagger.stats._full_data

    dilution = 0.5 * (1.0 - np.abs(data.Amix))
    dim      = func.total_npar

    # Compute likelihood terms
    if func.delta_split:
        omega_given = func.eval(params, data.eta,      data.prod_flav)
        omega_oscil = func.eval(params, data.eta, -1 * data.prod_flav)
    else:
        omega_given = func.eval(params, data.eta,      data.prod_flav)
        omega_oscil = omega_given
    Pi = (1.0 - omega_given) * (1.0 - dilution) + omega_oscil * dilution

    domega_given = func.gradient(params, data.eta,      data.prod_flav)  # Dispatches to gradient_split or gradient_averaged
    domega_oscil = func.gradient(params, data.eta, -1 * data.prod_flav)

    correct_tags = data.dec == data.prod_flav
    wrong_tags   = data.dec != data.prod_flav

    score_vector = np.zeros((dim, len(data.eta)))

    for i in range(dim):
        dPi = -domega_given[i] * (1.0 - dilution) + domega_oscil[i] * dilution

        score_vector[i][correct_tags] = dPi[correct_tags] / Pi[correct_tags]
        score_vector[i][wrong_tags]   = dPi[wrong_tags] / (1.0 - Pi[wrong_tags])


    score_vector[:,~data.tagged_sel] = 0.0

    return score_vector

def _get_sandwich_estimator_verbose(tagger1, tagger2):
    score_vector1= get_score_vector(tagger1)
    score_vector2= get_score_vector(tagger2)

    dim1 = score_vector1.shape[0]
    dim2 = score_vector2.shape[0]

    total_score = np.concatenate((score_vector1, score_vector2), axis=0)

    A = np.zeros((dim1 + dim2, dim1 + dim2))

    weights = tagger1.stats._full_data.weight


    for i in range(dim1 + dim2):
        for j in range(dim1 + dim2):
            A[i][j] = np.sum(total_score[i] * total_score[j]*weights)


    A_corrected = A.copy()
    A_corrected[dim1:dim1+dim2, 0:dim1] = 0.0
    A_corrected[0:dim1, dim1:dim1+dim2] = 0.0


    Ainv = np.linalg.inv(A_corrected)

    B = np.zeros((dim1 + dim2, dim1 + dim2))

    for i in range(dim1 + dim2):
        for j in range(dim1 + dim2):
            B[i][j] = np.sum(total_score[i] * total_score[j]*weights**2)


    cov_flav_base = Ainv @ B @ Ainv


    corr = np.zeros_like(cov_flav_base)
    for i in range(cov_flav_base.shape[0]):
        for j in range(cov_flav_base.shape[1]):
            corr[i][j] = cov_flav_base[i][j] / np.sqrt(cov_flav_base[i][i] * cov_flav_base[j][j])

    




    print("\n\n\n\n\n 1Tagger starts", flush = True)
    print("\n\n A starts", flush = True)
    print(A)
    print("\n\n A_corrected starts", flush = True)
    print(A_corrected)
    print("\n\n B starts", flush = True)
    print(B)
    print("\n\n Ainv starts", flush = True)
    print(Ainv)
    print("\n\n cov_flav_base starts", flush = True)
    print(cov_flav_base)
    print("\n\n corr starts", flush = True)
    print(corr)
    print("1Tagger ends \n\n\n\n\n ", flush = True)


    delOmegadelp_tagger1 = tagger1.stats.func_ref.gradient_averaged(tagger1.stats.params.params_average, tagger1.stats._tagdata.eta)
    delOmegadelp_tagger2 = tagger2.stats.func_ref.gradient_averaged(tagger2.stats.params.params_average, tagger2.stats._tagdata.eta)



    tagger1_sum_weights = tagger1.stats.cal_Nwts
    tagger2_sum_weights = tagger2.stats.cal_Nwts
    npar1 = tagger1.stats.params.npar
    npar2 = tagger2.stats.params.npar

    delDsqdelp_tagger1 = np.zeros(npar1 + npar2)
    delDsqdelp_tagger2 = np.zeros(npar1 + npar2)

    D_tagger1 = np.array(1 - 2*tagger1.stats._tagdata.omega)
    D_tagger2 = np.array(1 - 2*tagger2.stats._tagdata.omega)


    delDsqdelp_tagger1[:npar1]                = -4 * np.sum(tagger1.stats._tagdata.weight.to_numpy() * D_tagger1 * delOmegadelp_tagger1, axis=1)/tagger1_sum_weights
    delDsqdelp_tagger2[npar1:npar1+npar2] = -4 * np.sum(tagger2.stats._tagdata.weight.to_numpy() * D_tagger2 * delOmegadelp_tagger2, axis=1)/tagger2_sum_weights





    tagger1_base = np.block([[tagger1.stats.params._flavour2delta, np.zeros((dim1, dim2))], [np.zeros((dim2, dim1)), np.eye(dim2)]])

    tagger2_base = np.block([[np.eye(dim1), np.zeros((dim1, dim2))], [np.zeros((dim2, dim1)), tagger2.stats.params._flavour2delta]])

    cov_delta_base =  tagger2_base @ tagger1_base @ cov_flav_base @ tagger1_base.T @ tagger2_base.T

    if COV_DELTA_BASE is not None:
        print("\n\n sandwich cov_delta_base (replaced by COV_DELTA_BASE) starts", flush = True)
        print(cov_delta_base)
        cov_delta_base = np.asarray(COV_DELTA_BASE, dtype=np.float64)
        assert cov_delta_base.shape == (dim1 + dim2, dim1 + dim2), \
            f'COV_DELTA_BASE must have shape {(dim1 + dim2, dim1 + dim2)}, got {cov_delta_base.shape}'

    corr_delta_base = _correlation_from_covariance(cov_delta_base)
    delta_names = (
        _delta_parameter_names(dim1),
        _delta_parameter_names(dim2),
    )

    print("\n\n cov_delta_base starts", flush = True)
    print(cov_delta_base)
    print("\n\n corr_delta_base starts", flush = True)
    print(corr_delta_base)


    cov_ave_base = np.block([
        [cov_delta_base[   0:npar1,      0:npar1], cov_delta_base[   0:npar1,      dim1:dim1+npar2]], 
        [cov_delta_base[dim1:dim1+npar2, 0:npar1], cov_delta_base[dim1:dim1+npar2, dim1:dim1+npar2]]
    ])



    print("\n\n cov_ave_base starts", flush = True)
    print(cov_ave_base)


    delDsqdelp_stacked = np.stack((delDsqdelp_tagger1, delDsqdelp_tagger2), axis=0)

    cov_Dsq = delDsqdelp_stacked @ cov_ave_base @ delDsqdelp_stacked.T




    corr_Dsq = np.zeros_like(cov_Dsq)
    for i in range(cov_Dsq.shape[0]):
        for j in range(cov_Dsq.shape[1]):
            corr_Dsq[i][j] = cov_Dsq[i][j] / np.sqrt(cov_Dsq[i][i] * cov_Dsq[j][j])

    


    print("\n\n cov D^2 starts", flush = True)
    print(cov_Dsq)
    print('Uncertainty of D^2 for tagger 1:', np.sqrt(cov_Dsq[0][0]))
    print('Uncertainty of D^2 for tagger 2:', np.sqrt(cov_Dsq[1][1]))
    print("\n\n corr D^2 starts", flush = True)
    print(corr_Dsq)
    print("1Tagger ends \n\n\n\n\n ", flush = True)

    tagger1_eff = tagger1.stats.tagging_efficiency(calibrated = True)[0]
    tagger2_eff = tagger2.stats.tagging_efficiency(calibrated = True)[0]


    # jacobi_tagpower = np.array([[tagger1_eff, np.sqrt(tagger1_eff * tagger2_eff)], [np.sqrt(tagger1_eff * tagger2_eff), tagger2_eff]])
    jacobi_tagpower = np.array([[tagger1_eff, 0], [0, tagger2_eff]])

    cov_tagpower = jacobi_tagpower @ cov_Dsq @ jacobi_tagpower.T

    corr_tagpower = np.zeros_like(cov_tagpower)
    for i in range(cov_tagpower.shape[0]):
        for j in range(cov_tagpower.shape[1]):
            corr_tagpower[i][j] = cov_tagpower[i][j] / np.sqrt(cov_tagpower[i][i] * cov_tagpower[j][j])

    print("\n\n cov tagging power starts", flush = True)
    print(cov_tagpower)
    print('Uncertainty of tagging power for tagger 1:', np.sqrt(cov_tagpower[0][0]))
    print('Uncertainty of tagging power for tagger 2:', np.sqrt(cov_tagpower[1][1]))
    print("\n\n corr tagging power starts", flush = True)
    print(corr_tagpower)

    return cov_tagpower, corr_tagpower, corr_delta_base, delta_names, cov_delta_base


def _correlation_from_covariance(cov):
    """Return the correlation matrix belonging to a covariance matrix."""
    std = np.sqrt(np.diag(cov))
    return cov / np.outer(std, std)


def _delta_parameter_names(dim):
    """Return generic names for the ``dim`` delta-base parameters of a tagger."""
    return [f'par{i}' for i in range(dim)]


def get_sandwich_estimator(
    tagger1,
    tagger2,
    verbose=False,
    return_delta_correlation=False,
    return_delta_covariance=False,
):
    """Return the tagging-power covariance and correlation matrices.

    Parameters
    ----------
    tagger1, tagger2:
        Applied ``lhcb_ftcalib`` taggers built from corresponding event samples.
    verbose:
        Retain the detailed matrix dump from the original diagnostic script.
    return_delta_correlation:
        Additionally return the calibration-parameter correlation matrix in the
        delta base of both taggers and the corresponding parameter names
        ``(names_tagger1, names_tagger2)``.
    return_delta_covariance:
        Additionally return the calibration-parameter covariance matrix in the
        delta base of both taggers (after the correlation outputs, if any).

    This small, quiet wrapper is the supported entry point for other scripts.
    """
    if verbose:
        result = _get_sandwich_estimator_verbose(tagger1, tagger2)
    else:
        with redirect_stdout(StringIO()):
            result = _get_sandwich_estimator_verbose(tagger1, tagger2)
    cov_tagpower, corr_tagpower, corr_delta_base, delta_names, cov_delta_base = result
    output = (cov_tagpower, corr_tagpower)
    if return_delta_correlation:
        output += (corr_delta_base, delta_names)
    if return_delta_covariance:
        output += (cov_delta_base,)
    return output


def _load_combined_tagger(
    root_path,
    calibration_path,
    taggers,
    combined_tagger_name,
    mode,
    data_type,
    tree,
    tagger_type='Run3v1'
):
    """Construct one applied combined tagger for the sandwich calculation."""
    with uproot.open(root_path) as root_file:
        root_tree = root_file[tree]
        columns = ['B_ID', 'signal_weights'] if data_type == 'Data' else ['B_TRUEID']

        if mode != 'Bu':
            columns.append('B_TAU')
        if mode == 'Bs':
            columns.append('B_TAUERR')

        branch_names = {}
        for tagger in taggers:
            if tagger_type == 'Run3v0':
                col_names = (f'B_Run2_{tagger}_Omega', f'B_Run2_{tagger}_Dec')
                # col_names = (f'B_v0_{tagger}_TAGETA', f'B_v0_{tagger}_TAGDEC')
            else:
                col_names = (f'{tagger}_Eta', f'{tagger}_TagDec')
            
            branch_names[tagger] = col_names
            columns.extend(branch_names[tagger])
        dataframe = root_tree.arrays(columns, library='pd')
        del root_tree

    if data_type == 'Data':
        weights    = dataframe['signal_weights'].to_numpy()
        bid_column = 'B_ID'
    else:
        weights    = None
        bid_column = 'B_TRUEID'

    tau_ps     = dataframe['B_TAU'   ].to_numpy() if mode != 'Bu' else None
    tauerr_ps  = dataframe['B_TAUERR'].to_numpy() if mode == 'Bs' else None

    collection = ft.TargetTaggerCollection()
    for tagger in taggers:
        eta_column, decision_column = branch_names[tagger]
        tagger_object = ft.TargetTagger(
            tagger,
            eta_data  = dataframe[eta_column].to_numpy(),
            dec_data  = dataframe[decision_column].to_numpy(),
            B_ID      = dataframe[bid_column].to_numpy(),
            tau_ps    = tau_ps,
            tauerr_ps = tauerr_ps,
            weight    = weights,
            mode      = mode,
        )
        tagger_object.load(calibration_path, tagger_name=tagger, style='delta')
        tagger_object.apply()
        collection.add_taggers(tagger_object)

    if len(taggers) == 1:
        return collection[taggers[0]]

    combined = collection.combine_taggers(combined_tagger_name, calibrated=True)
    combined.load(
        calibration_path,
        tagger_name=combined_tagger_name,
        style='delta',
    )
    combined.apply()
    return combined


def calculate_tagging_power_correlation(
    calibration_files,
    taggers,
    mode='Bd',
    data_type='Data',
    tree='DecayTree;1',
    filename='combined_tagged.root',
    verbose=False,
    return_delta_correlation=False,
    return_delta_covariance=False,
):
    """Calculate the sandwich correlation for two combined calibrations.

    Each ROOT path and the combined-tagger name are inferred from the supplied
    calibration path and tagger list. With ``return_delta_correlation`` the
    delta-base parameter correlation matrix and parameter names are returned
    in addition to the tagging-power correlation. With
    ``return_delta_covariance`` the delta-base parameter covariance matrix is
    appended as well.
    """
    combined_root_files = [
        os.path.join(os.path.dirname(path), filename)
        for path in calibration_files
    ]
    tagger_types = [path.split('combinations')[1].split('/')[2] for path in combined_root_files]
    combined_tagger_name = '_'.join(taggers)
    combined_taggers = [
        _load_combined_tagger(
            root_path,
            calibration_path,
            taggers,
            combined_tagger_name,
            mode,
            data_type,
            tree,
            tagger_type=tagger_type
        )
        for root_path, calibration_path, tagger_type in zip(
            combined_root_files, calibration_files, tagger_types
        )
    ]
    _, correlation, *delta_outputs = get_sandwich_estimator(
        combined_taggers[0],
        combined_taggers[1],
        verbose,
        return_delta_correlation=return_delta_correlation,
        return_delta_covariance=return_delta_covariance,
    )

    if delta_outputs:
        res = (correlation, *delta_outputs)
    else:
        res = correlation

    return res


'''
Comparison of Run3v0 and Run3v1

Bd2JpsiKst V0 vs V1
python scripts/sandwich_correlation.py --labels V0 V1 --combined_root_files /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v0/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v1/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root --calibration_files /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v0/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/calibration.json /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/Run3v1/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSPion_SSProton_OSKaon_OSMuon_OSElectron/calibration.json --taggers SSPion SSProton OSKaon OSMuon OSElectron

Bd2JpsiKst Data vs MC
python scripts/sandwich_correlation.py  --labels Data MC  --combined_root_files /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_Data/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_MC/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root --calibration_files /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_Data/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/calibration.json /ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_MC/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/calibration.json --taggers SSPion SSProton OSKaon OSMuon OSElectron

Bs2DsPi V0 vs V1
python scripts/sandwich_correlation.py --labels V0 V1 --combined_root_files /ceph/users/togasa/FlavourTagging/Data/savedModels/Bs2DsPi/combinations/Run3/Run3v0/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSKaon_OSKaon_OSMuon_OSElectron/combined_tagged.root /ceph/users/togasa/FlavourTagging/Data/savedModels/Bs2DsPi/combinations/Run3/Run3v1/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSKaon_OSKaon_OSMuon_OSElectron/combined_tagged.root --calibration_files /ceph/users/togasa/FlavourTagging/Data/savedModels/Bs2DsPi/combinations/Run3/Run3v0/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSKaon_OSKaon_OSMuon_OSElectron/calibration.json /ceph/users/togasa/FlavourTagging/Data/savedModels/Bs2DsPi/combinations/Run3/Run3v1/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_edited_for_benchmark/SSKaon_OSKaon_OSMuon_OSElectron/calibration.json --taggers SSKaon OSKaon OSMuon OSElectron --data_type Data --mode Bs

Bd2JpsiKst MC vs MCcor, OSKaon & SSPion
python
scripts/sandwich_correlation.py
--labels
MC
MCcor
--combined_root_files
/ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_MC/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root
/ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_MC/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_pidcorr/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root
--calibration_files
/ceph/users/togasa/FlavourTagging/MC/savedModels/Bd2JpsiKst/OSKaon/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/12/lr0.0001_bs8192_nL8_nN32/testing/Data/mistag/calibration.json
/ceph/users/togasa/FlavourTagging/MC/savedModels/Bd2JpsiKst/OSKaon/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN_pidcorr/12/lr0.0001_bs8192_nL8_nN32/testing/Data/logit/calibration.json
--taggers
OSKaon
--data_type
Data
--mode
Bd



Bd2JpsiKst MC vs Data, OSKaon
python
scripts/sandwich_correlation.py
--labels
MC
Data
--combined_root_files
/ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_MC/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root
/ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_Data/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/combined_tagged.root
--calibration_files
/ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_MC/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/calibration.json
/ceph/users/togasa/FlavourTagging/Data/savedModels/Bd2JpsiKst/combinations/Run3/trained_Data/allBKGCAT_notSamePV_noOSP_SSK_balanced/union_PROBNN/SSPion_SSProton_OSKaon_OSMuon_OSElectron/calibration.json
--taggers
OSKaon
--data_type
Data
--mode
Bd


'''

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Script to estimate correlation between tagging power uncertainties using the a sandwich estimator.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--labels',              type=str, nargs='+', required=True, help='Labels for the different combined ROOT files.')
    parser.add_argument('--combined_root_files', type=str, nargs='+', required=True, help='Paths to the combined ROOT files for each label. Must be in the same order as the labels.')
    parser.add_argument('--calibration_files',   type=str, nargs='+', required=True, help='Paths to the calibration files for each label. Must be in the same order as the labels.')
    parser.add_argument('--taggers',             type=str, nargs='+', required=True, help='Names of the taggers to use for the correlation calculations.')
    parser.add_argument('--mode',                type=str,                           help='Mode of the decay. Used to determine the correct calibration file to use.', default='Bd',)
    parser.add_argument('--tree',                type=str,                           help='Name of the tree in the ROOT files to read.', default='DecayTree;1',)
    parser.add_argument('--outpath',             type=str,                           help='Path to where the output should be saved',    default='/ceph/users/togasa/FlavourTagging/comparisons/tagging_power_diff')
    parser.add_argument('--data_type',           type=str,                           help='Type of data to use. Can be either "Data" or "MC".', default='Data', choices=['Data', 'MC'])
    cfg = parser.parse_args()

    np.set_printoptions(linewidth=10_000)


    if cfg.data_type == 'Data':
        event_vars = ['B_ID', 'B_TAU', 'signal_weights']
        BID = 'B_ID'
    else:
        event_vars = ['B_TRUEID']
        BID = 'B_TRUEID'

    df = load_dataframes(cfg.combined_root_files, cfg.labels, event_vars, cfg.taggers)


    combined_taggers = []
    for label, calib_file in zip(cfg.labels, cfg.calibration_files):

        df_label = df[df['label'] == label]
        tagger_collection = ft.TargetTaggerCollection()
        for tagger in cfg.taggers:
            weights = None
            decay_time = None 
            if cfg.data_type == 'Data':
                weights = df_label['signal_weights'].to_numpy()
                decay_time = df_label['B_TAU'].to_numpy()
                

            tagger_obj = ft.TargetTagger(tagger,
                                         eta_data  =df_label[f'{tagger}_Eta'].to_numpy(), 
                                         dec_data  =df_label[f'{tagger}_TagDec'].to_numpy(), 
                                         B_ID      =df_label[BID].to_numpy(), 
                                         tau_ps    =decay_time, 
                                         weight    =weights,
                                         mode      =cfg.mode, 
                                        #  tauerr_ps =tau_ps_err,
                                        )
            tagger_obj.load(calib_file, tagger_name=tagger, style='delta')
            tagger_obj.apply()
            tagger_collection.add_taggers(tagger_obj)

            print(f'Tagging power of {label} {tagger}: {tagger_collection[tagger].stats.tagging_power(calibrated = True)}')

        # tagger_collection.load_calibrations(calib_file)
        # tagger_collection.apply()


        col_tagger = tagger_collection.combine_taggers('combined', calibrated = True)

        if len(cfg.taggers) > 1:
            col_tagger.load(calib_file, tagger_name='_'.join(cfg.taggers), style='delta')
            col_tagger.apply()
        else:
            col_tagger = tagger_collection[cfg.taggers[0]]

        tagger_df = col_tagger.get_dataframe('all')

        print(list(tagger_df.columns))

        print(f'Omega values for {label}:')

        print(list(df_label.columns))

        # print(df_label[f'{tagger}_TAGETA'].to_numpy())
        # print(tagger_df[f"{tagger}_TAGETA"].values)

        print(f'Tagging power of {label} combined: {col_tagger.stats.tagging_power(calibrated = True)}')

        print(f"minimizer values: {col_tagger.minimizer.values}", flush = True)

        combined_taggers.append(col_tagger)


    corrected_1Tagger_covariance(combined_taggers[0])
    corrected_1Tagger_covariance(combined_taggers[1])
    cov, _ = get_sandwich_estimator(
        combined_taggers[0], combined_taggers[1], verbose=True
    )

    print('\n\nTagger 0 in sandwhich script dataframe: \n', combined_taggers[0].stats._full_data)
    print('\n\nTagger 1 in sandwhich script dataframe: \n', combined_taggers[1].stats._full_data)

    tag_power1, stat_unc1, calib_unc_1 = np.array(combined_taggers[0].stats.tagging_power(calibrated = True))*100
    tag_power2, stat_unc2, calib_unc_2 = np.array(combined_taggers[1].stats.tagging_power(calibrated = True))*100
    

    diff_tagpower = tag_power1 - tag_power2

    diff_jacobi_calib = np.array([1, -1])
    diff_unc_calib = np.sqrt((diff_jacobi_calib @ cov @ diff_jacobi_calib.T))*100

    # The statistical components are assumed to be 100% correlated.
    diff_unc_stat = abs(stat_unc1 - stat_unc2)

    print('\n\n\n\n\n')
    print(f'Tagging power Tagger {cfg.labels[0]}: {tag_power1   } ± {np.sqrt(stat_unc1**2    + calib_unc_1**2   )} (± {stat_unc1    } (stat) ± {calib_unc_1   } (calib))')
    print(f'Tagging power Tagger {cfg.labels[1]}: {tag_power2   } ± {np.sqrt(stat_unc2**2    + calib_unc_2**2   )} (± {stat_unc2    } (stat) ± {calib_unc_2   } (calib))')
    print(f'Delta Tagging power:    {              diff_tagpower} ± {np.sqrt(diff_unc_stat**2+ diff_unc_calib**2)} (± {diff_unc_stat} (stat) ± {diff_unc_calib} (calib))', flush = True)
    print(f'Significance of Delta:  {              diff_tagpower/np.sqrt(diff_unc_stat**2+ diff_unc_calib**2)} sigma', flush = True)