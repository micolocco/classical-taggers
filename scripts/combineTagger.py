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

run2_taggers_variables = [
        'B_Run2_SSPion_Dec',
        'B_Run2_SSPion_Omega',
        'B_Run2_SSKaon_Dec',
        'B_Run2_SSKaon_Omega',
        'B_Run2_SSProton_Dec',
        'B_Run2_SSProton_Omega',
        'B_Run2_OSKaon_Dec',
        'B_Run2_OSKaon_Omega',
        'B_Run2_OSElectron_Dec',
        'B_Run2_OSElectron_Omega',
        'B_Run2_OSMuon_Dec',
        'B_Run2_OSMuon_Omega',
    ]


def get_bid_column(data_type):
    return 'B_ID' if data_type == 'Data' else 'B_TRUEID'


def build_calibration_dict(calibrations):
    """Convert list of calibrations to dictionary with tagger names as keys"""
    calibration_dict = {}
    for calibration in calibrations:
        splits = calibration.split('/')

        #find the first split that starts with SS or OS 
        tagger_name = next((s for s in splits if s.startswith(('SS', 'OS'))),None)
        
        if tagger_name is None:
            raise ValueError(f"Could not find tagger name in calibration path {calibration}. Expected a split starting with 'SS' or 'OS'.")        

        calibration_dict[tagger_name] = calibration
    print(f'Calibration dictionary: {calibration_dict}')
    return calibration_dict

def get_event_columns(data_type, decayType, id_columns=('file_id', 'RUNNUMBER', 'EVENTNUMBER', 'B_ID')):
    """Columns shared by all taggers (event identification, Run2 taggers, weights/decay time or truth ID)"""
    columns = list(id_columns) + run2_taggers_variables
    if data_type == 'Data':
        columns += ['signal_weights']
        if 'Bu' not in decayType:
            columns.append('B_TAU')
            if 'Bs' in decayType:
                columns.append('B_TAUERR')
    else:
        columns += ['B_TRUEID']
    return columns

def get_tagger_input_files(tagger, input_files, model_type):
    """Resolve the glob of input root files for a single tagger"""
    print(f'Base path {input_files}')

    # For SSKaon use trained_mc even if model_type is trained_Data
    if tagger == 'SSKaon' and 'Run3v' not in model_type:
        model_type_to_use = 'trained_MC'
        if model_type.endswith('BN'):
            model_type_to_use += '_BN'
    elif model_type == 'Run3v0':
        model_type_to_use = 'Run3v1' # V0 variables are included in every versions tuples, so any will do
    else:
        model_type_to_use = model_type

    path_model_type = input_files.split('/')[-1]
    input_path = input_files.replace(path_model_type, model_type_to_use)
    input_path = os.path.join(input_path.replace('tagger_placeholder', tagger), f'*.root')
    print(f'input path: {input_path}')
    return glob.glob(input_path)

def load_tagger_dataframe(tagger, input_files, columns, treename='DecayTree'):
    """Read all input files of a single tagger into one DataFrame with a unique event_entry per event"""
    all_vars = columns + [f'{tagger}_TagDec', f'{tagger}_Eta',f'{tagger}_CDEC', f'{tagger}_OMEGA', ] # f'{tagger}_OMEGA_ERR'

    # Loop over all files
    singleTagger_dataframes = []

    for i, f in enumerate(input_files):
        print(f"Reading input file {i+1}/{len(input_files)}: {f}", flush=True)
        print(f'Total RAM used: {psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2} MiB')
        with uproot.open(f) as _f:
            _df = _f[treename].arrays(all_vars, library="pd")
        _df.dropna(inplace=True)

        _df["event_entry"] = _df["file_id"].astype(str) + "_" + _df["RUNNUMBER"].astype(str) + "_" + _df["EVENTNUMBER"].astype(str)

        singleTagger_dataframes.append(_df)

    df_merged=pd.concat(singleTagger_dataframes, ignore_index=True)
    print( df_merged['event_entry'].nunique())
    assert df_merged['event_entry'].nunique() == len(df_merged), f"There are duplicate event entries in the merged DataFrame. Check {f}."

    df_merged = df_merged.groupby("event_entry").first().reset_index(drop=False)

    print(f"Tagger {tagger} has {len(df_merged)} entries, with {df_merged['event_entry'].nunique()} unique event entries, and {np.sum(df_merged[f"{tagger}_TagDec"] != 0)} tagged events.", flush=True)        
    return df_merged

def merge_tagger_dataframes(taggers_dataframes, tagger_names, data_type, decayType):
    """Outer-merge the per-tagger DataFrames on the common event columns"""
    for df in taggers_dataframes:
        print(df.columns)
        print(df.shape)
        print(df.head())
    assert all(taggers_dataframes[0].shape[1] == single_df.shape[1] for single_df in taggers_dataframes), "DataFrames have different number of columns. Check the input files."
    df = taggers_dataframes[0]
    common_columns = get_event_columns(data_type, decayType, id_columns=('B_ID', 'RUNNUMBER', 'EVENTNUMBER', 'file_id'))
    
    for single_df in taggers_dataframes[1:]:
        df = pd.merge(df, single_df, on=['event_entry']+common_columns, how='outer')

    for tagger in tagger_names:
        print(f"Tagger {tagger} has {len(df)} entries, with {df['event_entry'].nunique()} unique event entries, and {np.sum(df[f"{tagger}_TagDec"] != 0)} tagged events.", flush=True)        

    df.reset_index(drop=False, inplace=True)  # Reset index after merging
    print(df.shape)
    print(df.columns)
    print(df.head())

    #Print number of and rows containing NaN values 
    print(f'Number of rows containing NaN values: {df.isna().any(axis=1).sum()}')
    print(f'Number of NaN values in each column:\n{df.isna().sum()}')

    #print head of a dataframe where at least one of columns is NaN
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    print(df[df.isna().any(axis=1)].head(), flush = True)

    assert not df.isna().any().any(), "There are NaN values in the DataFrame. Please check the input files and merging process."
    return df

def load_data(cfg):
    """Load the input files of all taggers and merge them into a single DataFrame"""
    taggers_dataframes = []  # List to store DataFrames for each tagger
    # Loop over all taggers
    columns = get_event_columns(cfg.data_type, cfg.decayType)

    for tagger in cfg.tagger:
        print(f'Processing tagger {tagger}')
        input_files = get_tagger_input_files(tagger, cfg.input_files, cfg.model_type)
        taggers_dataframes.append(load_tagger_dataframe(tagger, input_files, columns, cfg.treename))

    return merge_tagger_dataframes(taggers_dataframes, cfg.tagger, cfg.data_type, cfg.decayType)

def get_event_info(df, data_type, decayType):
    """Extract B ID, signal weights, decay time (+ calibrated uncertainty) and mode used by ftcalib"""
    BID = get_bid_column(data_type)
    weights = None
    tau = None
    tau_ps_err = None
    mode = 'Bu'
    BIDs = df[BID].to_numpy()
    if data_type == 'Data':
        weights = df['signal_weights'].to_numpy()
        if 'Bu' not in decayType:
            tau = df['B_TAU'].to_numpy()
            mode = decayType[:2]
            if 'Bs' in decayType:
                tau_ps_err = df['B_TAUERR'].to_numpy()
                print(f"Applying decay time calibration for {mode} mode")
                print(f"Original head of tauerr_ps: {tau_ps_err[:5]}")  # Print first 5 values for debugging
                decayTime_calib_p = [0.011, 0.91, 0]
                tau_ps_err = np.polyval(decayTime_calib_p, tau_ps_err*1000)/1000
                print(f"Calibrated head of tauerr_ps: {tau_ps_err[:5]}")  # Print first 5 values for debugging
    return BIDs, weights, tau, tau_ps_err, mode

def calibrate_taggers(df, tagger_names, run, calibration_dict, BIDs, mode, tau, tau_ps_err, weights, outputPath, save_outputs=True):
    """Calibrate (Run2) or apply the loaded calibration (Run3) to each tagger. Adds the calibrated
    CDEC/OMEGA columns to df in place and returns the tagger collection."""
    if run == 'Run2':
        taggers = ft.TaggerCollection() 
    else:
        taggers = ft.TargetTaggerCollection()

    print(f"Using mode {mode} for the combination")
    print(f"Tau_ps: {tau}")
    print(f"Tau_ps_err: {tau_ps_err}")

    for tagger in tagger_names:
        if run == 'Run2':
            eta_col = f'B_{run}_{tagger}_Omega'
            dec_col = f'B_{run}_{tagger}_Dec'
            tagger_class = ft.Tagger
        else:
            eta_col = f'{tagger}_Eta'
            dec_col = f'{tagger}_TagDec'
            tagger_class = ft.TargetTagger

        print(f"eta_col: {eta_col}, dec_col: {dec_col}, tagger_class: {tagger_class}")

        tagger_obj = tagger_class(tagger,
                                  eta_data  = df[eta_col], 
                                  dec_data  = df[dec_col], 
                                  B_ID      = BIDs, 
                                  mode      = mode, 
                                  tau_ps    = tau, 
                                  tauerr_ps = tau_ps_err,
                                  weight    = weights)

        print(f"Tagger {tagger} has {np.sum(np.logical_and(df[dec_col] != 0, df[eta_col] < 0.5))} tagged events before calibration")

        print(f"Tagger {tagger} has Ntagged of {tagger_obj.stats.Nt} before calibration")
        print(f"Tagger {tagger} has manuel Ntagged of {np.sum(np.logical_and(tagger_obj.stats._full_data["dec"] != 0, tagger_obj.stats._full_data["eta"] < 0.5))} before calibration")

        eta_read = df[eta_col].to_numpy()
        eta_ft = tagger_obj.stats._full_data["eta"]

        df_eta = pd.DataFrame({'eta_read': eta_read, 'eta_ft': eta_ft})

        df_eta.to_csv(f'eta_comparison_{tagger}.csv', index=False)

        if run == 'Run2':
            print(f"Calibrating {tagger}")
            tagger_obj.set_calibration(ft.PolynomialCalibration(npar=2, link=ft.link.logit))
            tagger_obj.calibrate()
        else:
            print(f"Loading calibration for {tagger} from {calibration_dict[tagger]}")
            tagger_obj.load(calibration_dict[tagger], tagger_name = tagger, style='delta')
            tagger_obj.apply()

        if save_outputs:
            ft.save_calibration(taggers=tagger_obj, title=f"calibration.json", save_path=outputPath)
            
        print(f"Tagger {tagger} has loaded tagging power of {tagger_obj.stats.tagging_power(calibrated=True)}")
        print(f"Tagger {tagger} has Ntagged of {tagger_obj.stats.Nt} after calibration")

        tagger_df = tagger_obj.get_dataframe('all')
        print('Calibrated tagging information')
        print(tagger_df.head())
        df[f"{tagger}_CDEC"] = tagger_df[f"{tagger}_CDEC"].values
        df[f"{tagger}_OMEGA"] = tagger_df[f"{tagger}_OMEGA"].values
        # df[f"{tagger}_OMEGA_ERR"] = tagger_df[f"{tagger}_OMEGA_ERR"].values

        print(f'{tagger} has loaded tagging power of {tagger_obj.stats.tagging_power(calibrated=True)}')

        taggers.add_taggers(tagger_obj)

        print(f"Checking taggers after addition: {taggers._taggers}")

    return taggers

def combine_and_calibrate(df, taggers, combinationName, BIDs, mode, tau, tau_ps_err, weights, npar=2):
    """Combine the calibrated taggers and calibrate the combination.
    Returns the (possibly masked) df with the combination CDEC/OMEGA columns and the calibrated combination tagger."""
    target_combination = taggers.combine_taggers(f'{combinationName}', calibrated=True)

    print(type(target_combination))

    uncali_combined_df = target_combination.get_dataframe('all') #individual taggers calibrated but not the combination

    # When the Taggingefficiency is pretty much 1, it can happen that the untagged events all have a negative sWeight
    # causing problems in the determination of the statistical uncertainty of the tagging power. In this case,
    # simply drop the untagged events from the dataframe. As long as these are very few events, this should not 
    # significantly affect the tagging power.

    uncali_combined_df['signal_weights'] = weights
    sum_weights_untagged = np.sum(uncali_combined_df.loc[uncali_combined_df[f'{combinationName}_DEC'] == 0, 'signal_weights'])
    if sum_weights_untagged < 0:
        if np.sum(uncali_combined_df[f'{combinationName}_DEC'] == 0)/len(uncali_combined_df) < 1e-4:
            print(f"Warning: The sum of weights for untagged events is negative ({sum_weights_untagged}). Dropping untagged events from the dataframe.")

            mask = uncali_combined_df[f'{combinationName}_DEC'] != 0
            uncali_combined_df = uncali_combined_df[mask]
            weights = weights[mask]
            BIDs = BIDs[mask]
            tau = tau[mask] if tau is not None else None
            tau_ps_err = tau_ps_err[mask] if tau_ps_err is not None else None
            df = df[mask]
        else:
            raise ValueError(f"Error: The sum of weights for untagged events is negative ({sum_weights_untagged}).")

    tagger_combination = ft.Tagger(f'{combinationName}',
                                    eta_data  = uncali_combined_df[f'{combinationName}_ETA'].to_numpy(),
                                    dec_data  = uncali_combined_df[f'{combinationName}_DEC'].to_numpy(),
                                    B_ID      = BIDs, 
                                    mode      = mode,
                                    tau_ps    = tau,
                                    tauerr_ps = tau_ps_err,
                                    weight    = weights)
    
    # tagger_combination.set_calibration(ft.PolynomialCalibration(npar=npar, link=ft.link.logit))
    tagger_combination.set_calibration(ft.PolynomialCalibration(npar=npar, link=ft.link.mistag))

    # And calibrate this tagger again
    tagger_combination.calibrate()

    print("\n\nCalibration completed. Correlation matrix of the calibration parameters in...")

    print(f"Average base:")
    cov = np.array(tagger_combination.covariance_average())
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    print(corr)
    print("\n\n")
    print(f"Delta base:")
    cov = np.array(tagger_combination.covariance_delta())
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    print(corr)
    print("\n\n")
    print(f"Flavour base:")
    cov = np.array(tagger_combination.covariance_flavour())
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    print(corr)
    print("\n\n")

    tagger_df = tagger_combination.get_dataframe('all')
    df[f"{combinationName}_CDEC"] = tagger_df[f"{combinationName}_CDEC"].values
    df[f"{combinationName}_OMEGA"] = tagger_df[f"{combinationName}_OMEGA"].values

    return df, tagger_combination

def plot_and_save_calibrations(taggers, tagger_combination, outputPath):
    taggers.plot_calibration_curves(savepath = outputPath, omega_range="minimal", nbins=10)
    taggers.plot_calibration_curves_smooth(savepath = outputPath, omega_range="minimal", nbins=10, smoothing='kde')
    
    ft.plotting.plot_calibration_curve(tagger_combination, savepath=outputPath)
    ft.plotting.plot_calibration_curve_smooth(tagger_combination, savepath=outputPath, smoothing='kde')

    ft.save_calibration(taggers=tagger_combination, title="calibration.json", save_path=outputPath)

    print(type(tagger_combination))
    # class_indices = df[BID].values
    # class_label_dict = {521: '$B^+$', -521: '$B^-$', 511: '$B^0$', -511: r'$\overline{B}^0$'}
    # taggers.draw_split_calibration_curve(nrows = 1, ncols = 2, class_indices = class_indices, class_label_dict = class_label_dict,
    #                                         file_name = 'split_calibration_curves.pdf', savepath = f'{outputPath}', omega_range="minimal", 
    #                                         nbins = 10, x_scale = 'linear', y_scale = 'linear')
    
    # ft.plotting.draw_split_calibration_curve(tagger_combination, nrows = 1, ncols = 2, class_indices = class_indices, class_label_dict = class_label_dict,
    #                                         file_name = 'split_calibration_curves.pdf', savepath = f'{outputPath}', omega_range="minimal", 
    #                                         nbins = 10, x_scale = 'linear', y_scale = 'linear')

def get_combination_performance(tagger_combination):
    """Tagging efficiency, effective mistag and tagging power of the combination, before and after calibration,
    and the calibration parameters of the combination"""
    info_dict = {"TaggingEfficiency"     : tagger_combination.stats.tagging_efficiency(calibrated = False),
                 "EffectiveMistag"        : tagger_combination.stats.effective_mistag(  calibrated = False),
                 "TaggingPower"           : tagger_combination.stats.tagging_power(     calibrated = False),
                 "TaggingEfficiency_Cali" : tagger_combination.stats.tagging_efficiency(calibrated = True ), 
                 "EffectiveMistag_Cali"   : tagger_combination.stats.effective_mistag(  calibrated = True ), 
                 "TaggingPower_Cali"      : tagger_combination.stats.tagging_power(     calibrated = True ),}
    params = tagger_combination.stats.params
    npar = len(params.params_delta) // 2
    for i in range(npar):
        info_dict[f"Fitpar_p{i}"]      = [params.params_delta[i],      params.errors_delta[i]]
        info_dict[f"Fitpar_deltap{i}"] = [params.params_delta[i+npar], params.errors_delta[i+npar]]
    return info_dict

def print_combination_performance(info_dict):
    # Process the data
    processed_data = {key: pyTrain.propagate_and_round(value, 'Fitpar' not in key) for key, value in info_dict.items()}
    # Format the output
    formatted_data = {key: f"{values[0]} +- {values[1]}" if len(values) > 1 else values[0] for key, values in processed_data.items()}
    for key, value in formatted_data.items():
        print(f"{key}: {value}")
    print("\n")
    return formatted_data

def save_combined_dataframe(df, outputPath):
    """save the dataframe with all tagging information to root file"""
    df.drop(columns=['event_entry'], inplace=True)
    compression = uproot.ZSTD(9)

    with uproot.recreate(f"{outputPath}/combined_tagged.root", compression=compression) as file:
        file["DecayTree"] = df
    print(f'File with combined tagging information created at {outputPath}/combined_tagged.root')

def run_combination(cfg, df=None, save_outputs=True):
    """Full combination workflow. Pass a pre-loaded df (e.g. a bootstrap sample of load_data(cfg))
    to skip reading the input files. Returns the final df, the tagger collection, the combination
    tagger and its performance dictionary."""
    calibration_dict = build_calibration_dict(cfg.calibrations)

    if df is None:
        df = load_data(cfg)

    BIDs, weights, tau, tau_ps_err, mode = get_event_info(df, cfg.data_type, cfg.decayType)

    taggers = calibrate_taggers(df, cfg.tagger, cfg.run, calibration_dict, BIDs, mode, tau, tau_ps_err, weights, cfg.outputPath, save_outputs=save_outputs)

    df, tagger_combination = combine_and_calibrate(df, taggers, cfg.combinationName, BIDs, mode, tau, tau_ps_err, weights)

    if save_outputs:
        plot_and_save_calibrations(taggers, tagger_combination, cfg.outputPath)

    print(f'{cfg.run} combination created at {cfg.outputPath}')
    print(f"Tagger: {cfg.combinationName}")
    info_dict = get_combination_performance(tagger_combination)
    print_combination_performance(info_dict)

    if save_outputs:
        save_combined_dataframe(df, cfg.outputPath)

    return df, taggers, tagger_combination, info_dict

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

    print(f'Combining taggers started on {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    cfg = parser.parse_args()
    pprint(cfg)

    run_combination(cfg)
