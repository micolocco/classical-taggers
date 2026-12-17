import uproot 
import numpy as np
import pandas as pd
import argparse
from scripts.preSelections import apply_preSelections, extract_selection_var
from glob import glob
import re
import matplotlib.pyplot as plt
from os.path import join
from pprint import pprint
from tqdm import tqdm

def tagger_from_cut_file(cut_file):
    # Search through the pass, including the filename, for a word starting with either SS or OS
    match = re.search(r'\b(SS|OS)\w*\b', cut_file)
    if match:
        return match.group(0)

def make_histogram_grid(df, vars, weights_col=None):
    num_vars = len(vars)
    fig, axs = plt.subplots(num_vars, num_vars, figsize=(4*num_vars, 4*num_vars))

    log_vars = ['B_Tr_T_PX', 'B_Tr_T_PY', ]

    for i in range(num_vars):
        for j in range(num_vars):
            ax = axs[i, j]

            if weights_col is not None:
                weights = df[weights_col]
            else:
                weights = None

            if i == j:
                # 1D histogram on the diagonal
                ax.hist(df[vars[i]], bins=50, weights=weights, alpha=0.7)
                ax.set_xlabel(vars[i])
                if vars[i] in log_vars:
                    ax.set_yscale('log')
                if weights_col is not None:
                    ax.set_ylabel('Weighted Count')
                else:
                    ax.set_ylabel('Count')

            else:
                # 2D histogram for off-diagonal
                h = ax.hist2d(df[vars[j]], df[vars[i]], bins=50, weights=weights, cmap='Blues')
                plt.colorbar(h[3], ax=ax)
                ax.set_xlabel(vars[j])
                ax.set_ylabel(vars[i])

    plt.tight_layout()
    return fig

def all_decays_hist(df_dict, vars, weights_col=None):
    num_vars = len(vars)
    fig, axs = plt.subplots(1, num_vars, figsize=(6*num_vars, 6))

    for i in range(num_vars):
        ax = axs[i]

        if weights_col is not None:
            weights = df_dict[weights_col]
        else:
            weights = None

        sorted_dict = {k: df[vars[i]].sort_values() for k, df in df_dict.items()}

        print(f"Lower bound index for each decay type: {[int(len(sorted_dict[k])*0.005) for k in sorted_dict]} with lengths {[len(sorted_dict[k]) for k in sorted_dict]}", flush=True)
        print(f"Upper bound index for each decay type: {[int(len(sorted_dict[k])*0.995) for k in sorted_dict]} with lengths {[len(sorted_dict[k]) for k in sorted_dict]}", flush=True)


        plot_min = min([sorted_dict[k].iloc[int(len(sorted_dict[k])*0.005)] for k in sorted_dict if len(sorted_dict[k]) > 0])
        plot_max = max([sorted_dict[k].iloc[int(len(sorted_dict[k])*0.995)] for k in sorted_dict if len(sorted_dict[k]) > 0])

        bins = np.linspace(plot_min, plot_max, 50)

        # 1D histogram for each decay type
        for decay, df in df_dict.items():
            if len(df) > 0:
                ax.hist(df[vars[i]], bins=bins, weights=weights, alpha=0.5, label=decay, density=True)

        ax.set_yscale('log')
        ax.set_xlabel(vars[i])

        if weights_col is not None:
            ax.set_ylabel('Weighted density')
        else:
            ax.set_ylabel('Density')
        ax.legend()
    plt.tight_layout()
    return fig

'''
#data
python \
scripts/kinematics.py \
--input_path '/ceph/users/togasa/FlavourTagging/v1_tuples/Data/NTuples/3_event_selected/{decay}/test/*.root' \
--cut_path '/home/togasa/classical-taggers/cuts/{decay}/*/allBKGCAT_notSamePV_noOSP_SSK_balanced.txt' \
--output_path /ceph/users/togasa/collected_pdfs/B_kinematics/allBKGCAT_notSamePV_noOSP_SSK_balanced \
--data_type Data \
--decay_types Bd2JpsiKst Bs2DsPi Bu2JpsiK

'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply event selection to a ROOT file and save the result as a CSV file.")
    parser.add_argument("--input_path", type=str, help="Path to the input ROOT files including wildcards with {decay} as a placeholder.")
    parser.add_argument("--cut_path", type=str, help="Path to the track selection files including wildcards with {decay} as a placeholder.")
    parser.add_argument("--output_path", type=str, help="Path to save the output CSV file.")
    parser.add_argument("--decay_types", type=str, nargs='+', help="Decay types for the selection (e.g., Bs2DsPi).")
    parser.add_argument("--data_type", type=str, choices=['Data', 'MC'], help="Type of data: Data or MC.")
    parser.add_argument("--treename", type=str, default="DecayTree", help="Name of the tree in the ROOT file.")
    args = parser.parse_args()
    pprint(args)

    selection_vars = []
    decay_cut_files = {}
    for decay in args.decay_types:
        cut_files = glob(args.cut_path.replace("{decay}", decay))
        decay_cut_files[decay] = cut_files

        for cut_file in cut_files:
            selection_vars.extend(extract_selection_var(cut_file))
            print(f"cut_file: {cut_file}, extracted selection_vars: {extract_selection_var(cut_file)}", flush=True)

        selection_vars = list(set(selection_vars))  # Remove duplicates

    
    if args.data_type == 'Data' and 'B_Tr_T_Origin_Flag' in selection_vars:
        selection_vars += ["B_Tr_T_IsInTree"]
        selection_vars.remove('B_Tr_T_Origin_Flag') 


    print(f"cut_files: {decay_cut_files}", flush = True)
    print(f"selection_vars: {selection_vars}", flush = True)



    vars = selection_vars + ['B_Tr_T_PX', 'B_Tr_T_PY', 'B_Tr_T_Eta', 'file_id', 'RUNNUMBER', 'EVENTNUMBER', ]
    weight_vars = ['signal_weights', 'file_id', 'RUNNUMBER', 'EVENTNUMBER',]

    decay_dfs = {}
    taggers = {}
    for decay in args.decay_types:
        # Load the ROOT file
        dfs = []
        for input_file in tqdm(glob(args.input_path.replace("{decay}", decay)), desc=f"Loading {decay} files"):
            with uproot.open(input_file) as f:
                tree = f['DecayTree']
                df = tree.arrays(vars, library='pd')
                df["event_entry"] = df["file_id"].astype(str) + "_" + df["RUNNUMBER"].astype(str) + "_" + df["EVENTNUMBER"].astype(str)
                dfs.append(df)

        # Concatenate the DataFrames
        df = pd.concat(dfs, ignore_index=True)

        # Only keep tracks that pass one of the pre-selections
        df['selected'] = 0
        df['tagging_track'] = ''
        for cut_file in decay_cut_files[decay]:
            tagger_name = tagger_from_cut_file(cut_file)
            taggers[decay] = taggers.get(decay, []) + [tagger_name]

            df = apply_preSelections(None, cut_file, args.treename, None, False, args.data_type, decay, df=df)

            df.loc[df['selected'] == 1, 'tagging_track'] = tagger_name
            df['selected'] = 0  # Reset for the next cut file

        df = df.loc[df['tagging_track'] != '']

        decay_dfs[decay] = df

        print(f"Final DataFrame shape for {decay}: {df.shape}", flush = True)
        print(f"Number of tracks from {decay} per tagger:\n{df['tagging_track'].value_counts()}", flush = True)

    for decay, df in decay_dfs.items():
        print("Creating histogramm for total tracks", flush = True)
        fig = make_histogram_grid(df, ['B_Tr_T_PX', 'B_Tr_T_PY', 'B_Tr_T_Eta'])
        fig.savefig(join(args.output_path, f'{decay}_all_tracks.pdf'))

        for tagger in taggers[decay]:
            print(f"Creating histogramm for {tagger} tracks", flush = True)
            fig = make_histogram_grid(df[df['tagging_track'] == tagger], ['B_Tr_T_PX', 'B_Tr_T_PY', 'B_Tr_T_Eta'])
            fig.savefig(join(args.output_path, f'{decay}_{tagger}_tracks.pdf'))

    fig = all_decays_hist(decay_dfs, ['B_Tr_T_PX', 'B_Tr_T_PY', 'B_Tr_T_Eta'],)
    fig.savefig(join(args.output_path, f'all_decays_all_tracks.pdf'))

    tagger_set = set()
    for decay, df in decay_dfs.items():
        tagger_set.update(df['tagging_track'].unique())

    for tagger in tagger_set:
        fig = all_decays_hist({decay: df[df['tagging_track'] == tagger] for decay, df in decay_dfs.items()}, ['B_Tr_T_PX', 'B_Tr_T_PY', 'B_Tr_T_Eta'])
        fig.savefig(join(args.output_path, f'all_decays_{tagger}_tracks.pdf'))

    


