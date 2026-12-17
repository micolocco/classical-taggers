import sys
import numpy as np
import time
import uproot
import pandas as pd
from matplotlib import pyplot as plt
from IPython import embed
import os
import argparse
from pprint import pprint
import lhcb_ftcalib as ft
ft.constants.propagate_errors = True 
import datetime
import glob
# Local import
import scripts.pyTorchTraining as pyTrain
from scripts.NNModel import NeuralNetwork
from scripts import ranges, nice_names, matplotlib_lhcb_style
matplotlib_lhcb_style(plt)
import psutil
from scripts.combineTagger import run_combination, load_data
from scripts.tagging_power_diff import calc_correlation_with_dilution
from scripts.bootstrap_callibration.correlation_estimators import PER_EVENT_ESTIMATORS, correlation_ratio
from tqdm import tqdm
from contextlib import redirect_stdout, redirect_stderr
import multiprocessing as mp

def run_combination_logged(cfg, df, log_file):
    """Run the combination with all of its printed output written to log_file"""
    with open(log_file, 'w') as f, redirect_stdout(f), redirect_stderr(f):
        return run_combination(cfg, df, save_outputs = False)


def combination_correlations(df_this, df_compare):
    """Correlation and diluted correlation (tagging_power_diff.py) between the combinations of both calibrations, and
    the Pearson correlation of their mistags on events tagged by both. df_this and df_compare hold the CDEC and OMEGA
    columns of the combination.

    The correlations of P(B) and of the mistags on events tagged by both are also computed with the estimators of
    PER_EVENT_ESTIMATORS ('<column>_<estimator>') and as correlation ratios of each combination given the other one
    ('<column>_eta_given_this', '<column>_eta_given_compare'). allevents_correlation is the correlation of the signed
    dilutions d = CDEC (1 - 2 OMEGA) of all events with d = 0 if untagged,
    Σ d_this d_compare / sqrt(Σ d_this² Σ d_compare²). See correlation_estimators.md"""
    df_both = pd.concat([df_this.set_axis(['this_CDEC', 'this_OMEGA'], axis=1),
                         df_compare.set_axis(['compare_CDEC', 'compare_OMEGA'], axis=1)], axis=1)
    for name in ('this', 'compare'):
        # Events dropped by only one of the calibrations (see combine_and_calibrate) are untagged by it
        df_both[f'{name}_CDEC'] = df_both[f'{name}_CDEC'].fillna(0)
        # Probability of being B, as in tagging_power_diff.py
        df_both[f'{name}_Prob_B'] = 0.5 + df_both[f'{name}_CDEC'] * (0.5 - df_both[f'{name}_OMEGA'])

    df_corr = pd.DataFrame(columns=['tagger1', 'tagger2', 'frac_uncorrelated', 'frac_opposite', 'correlation', 'diluted_correlation'])
    calc_correlation_with_dilution(df_both, 'this', 'compare', df_corr)

    both_tagged = (df_both['this_CDEC'] != 0) & (df_both['compare_CDEC'] != 0)
    correlations = {'correlation'        : df_corr['correlation'].iloc[0],
                    'diluted_correlation': df_corr['diluted_correlation'].iloc[0],
                    'mistag_correlation' : df_both.loc[both_tagged, 'this_OMEGA'].corr(df_both.loc[both_tagged, 'compare_OMEGA'])}

    for column, variable in (('correlation', 'Prob_B'), ('mistag_correlation', 'OMEGA')):
        this = df_both.loc[both_tagged, f'this_{variable}'].to_numpy()
        compare = df_both.loc[both_tagged, f'compare_{variable}'].to_numpy()
        for name, estimator in PER_EVENT_ESTIMATORS.items():
            correlations[f'{column}_{name}'] = estimator(this, compare)
        correlations[f'{column}_eta_given_this'] = correlation_ratio(this, compare)
        correlations[f'{column}_eta_given_compare'] = correlation_ratio(compare, this)

    # Signed dilution, 0 for untagged events and for events dropped by one of the calibrations (OMEGA is NaN)
    d_this = (df_both['this_CDEC'] * (1 - 2*df_both['this_OMEGA'])).fillna(0)
    d_compare = (df_both['compare_CDEC'] * (1 - 2*df_both['compare_OMEGA'])).fillna(0)
    correlations['allevents_correlation'] = (d_this*d_compare).sum() / np.sqrt((d_this**2).sum() * (d_compare**2).sum())
    return correlations


def run_sample(df_sample, log_name):
    """Run the combination on df_sample and return its flattened performance including the calibrated <D^2>. If a
    comparison calibration is given, it is combined on the same events and its <D^2> and the correlations between both
    combinations are added. cfg, cfg_compare and log_dir are inherited from the parent process"""
    cols = [f'{cfg.combinationName}_CDEC', f'{cfg.combinationName}_OMEGA']

    df_this, _, tagger_combination, info = run_combination_logged(cfg, df_sample, os.path.join(log_dir, f'{log_name}.log'))
    info['DilutionSquared_Cali'] = tagger_combination.stats.dilution_squared(calibrated=True)
    row = flatten_info(info)

    if cfg_compare is not None:
        # Copy the combination, the comparison calibration overwrites its columns of df_sample in place
        df_this = df_this[cols].copy()
        df_compare, _, compare_combination, _ = run_combination_logged(cfg_compare, df_sample, os.path.join(log_dir, f'{log_name}_compare.log'))
        compare_info = {'DilutionSquared_Cali': compare_combination.stats.dilution_squared(calibrated=True)}
        row.update({f'compare_{key}': value for key, value in flatten_info(compare_info).items()})
        row.update(combination_correlations(df_this, df_compare[cols]))

    return row


def run_bootstrap(i):
    """Run the combination on bootstrap sample i. Runs in a forked child process, cfg, cfg_compare, df, sweightSum
    and log_dir are inherited from the parent process"""
    # Unique index, so the combinations of both calibrations can be matched event by event
    df_boot = df.sample(frac=1, replace=True, random_state=i).reset_index(drop=True)
    sweightSum_boot = df_boot['signal_weights'].sum()

    return {'idx': i, 'sweightsum_ratio': sweightSum_boot / sweightSum, **run_sample(df_boot, f'bootstrap_{i}')}


SHORT_NAMES = {"TaggingEfficiency"      : "TagEff",
               "EffectiveMistag"        : "EffMis",
               "TaggingPower"           : "TagPow",
               "TaggingEfficiency_Cali" : "TagEff_Cali",
               "EffectiveMistag_Cali"   : "EffMis_Cali",
               "TaggingPower_Cali"      : "TagPow_Cali",
               "DilutionSquared_Cali"   : "DilSq_Cali",}
# value, statistical uncertainty and (calibrated values only) calibration uncertainty
UNC_SUFFIXES = ["", "_stat", "_calib"]


def flatten_info(info):
    """Split the [value, stat(, calib)] lists of the performance dictionary into separate columns"""
    row = {}
    for key, values in info.items():
        name = SHORT_NAMES.get(key, key.replace("Fitpar_", ""))
        for suffix, value in zip(UNC_SUFFIXES, values):
            row[name + suffix] = value
    return row


def to_aligned_csv(df, filename, sep=","):
    data = df.astype(str)

    widths = {
        col: max(len(str(col)), data[col].str.len().max())
        for col in df.columns
    }

    with open(filename, "w", encoding="utf-8", newline="") as f:
        f.write(sep.join(str(col).ljust(widths[col]) for col in df.columns) + "\n")

        for row in data.itertuples(index=False, name=None):
            f.write(sep.join(
                value.ljust(widths[col])
                for col, value in zip(df.columns, row)
            ) + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Combine the taggers',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--tagger', help='List of taggers/single tagger', nargs='+', required=True)
    parser.add_argument('--decayType', help='Decay used for the calibration', type=str)
    parser.add_argument('--outputPath', help='Name of the output dir', type=str,)
    parser.add_argument('--treename', help='Tree name of the raw ntuples', type=str, default='DecayTree')
    parser.add_argument('--cut', help='Cut desired, only used for Run3', type=str, required=True)
    parser.add_argument('--features', help='Input features used for NN training, only used for Run3',) 
    parser.add_argument('--run', help='Whether Run3 or Run2 combination should be computed', type=str, choices=('Run3', 'Run2'))
    parser.add_argument('--combinationName', help='Name used for the output combination', type=str)
    parser.add_argument('--data_type', help='Type of data used for calibration: Data or MC', type=str, choices=('Data', 'MC'))
    parser.add_argument('--input_files', help='Path to the input files used for the combination, used to find the data files. tagger_placeholder is used as used as placeholder for the tagger name', type=str)
    parser.add_argument('--model_type', help='Model type used for the combination, e.g. Run3v1 or trained_MC', type=str)
    parser.add_argument('--calibrations', help='List of calibration json files for each tagger, only used for Run3', nargs='*')
    parser.add_argument('--n_bootstrap', help='Number of bootstrap samples to use for the combination', type=int, default=1)
    parser.add_argument('--threads', help='Number of bootstrap samples processed in parallel', type=int, default=4)
    parser.add_argument('--compare_run', help='Run of a second calibration (Run2: Run3v0 taggers) that is combined on the same samples to add its <D^2> and the correlations between both combinations. Not done if not given', type=str, choices=('Run3', 'Run2'))
    parser.add_argument('--compare_calibrations', help='List of calibration json files for each tagger of the second calibration, only used for Run3', nargs='*', default=[])

    print(f'Combining taggers started on {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    cfg = parser.parse_args()
    pprint(cfg)

    # The second calibration uses the same input data, only the run and the calibrations differ
    cfg_compare = None
    if cfg.compare_run is not None:
        cfg_compare = argparse.Namespace(**{**vars(cfg), 'run': cfg.compare_run, 'calibrations': cfg.compare_calibrations})

    df = load_data(cfg)

    sweightSum = df['signal_weights'].sum()

    results = []

    log_dir = os.path.join(cfg.outputPath, 'bootstrap_logs')
    os.makedirs(log_dir, exist_ok=True)
    print(f"Writing the output of each bootstrap sample to {log_dir}")

    results.append({'idx': -1, 'sweightsum_ratio': 1.0, **run_sample(df, 'baseline')})

    # Every bootstrap sample runs in a fresh forked process (maxtasksperchild=1), so memory that lhcb_ftcalib
    # does not release is returned to the OS once the sample is done. Forking shares df with the children
    # copy-on-write, so it is neither reloaded nor pickled.
    with mp.get_context('fork').Pool(processes=cfg.threads, maxtasksperchild=1) as pool:
        for row in tqdm(pool.imap(run_bootstrap, range(cfg.n_bootstrap)), total=cfg.n_bootstrap, desc="Bootstrap samples"):
            results.append(row)

    result_df = pd.DataFrame(results)

    to_aligned_csv(result_df, os.path.join(cfg.outputPath, f"bootstrap_results.csv"), sep=",")
