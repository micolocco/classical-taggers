import numpy as np
from torch.utils.data import DataLoader
import uproot
import pandas as pd
from inputDataset import inputDataset
from IPython import embed
import os
import argparse
from pprint import pprint
import yaml
from os.path import join
from matplotlib import pyplot as plt
from scripts import ranges, nice_names, matplotlib_lhcb_style
# Local import
import scripts.pyTorchTraining as pyTrain
from scripts.NNModel import NeuralNetwork
matplotlib_lhcb_style(plt)
from scripts.train_tagger import get_architecture
import lhcb_ftcalib as ft
from scripts.adding_features import get_mass_label


def plot_tagDec(tagger, df_TagParticles, plotPath):
    plt.figure()
    plt.yscale("log")
    print(f'Eta range is [{df_TagParticles[f"{tagger}_Eta"].min(), df_TagParticles[f"{tagger}_Eta"].max()}]')
    plt.hist(df_TagParticles.loc[(df_TagParticles[f"{tagger}_TagDec"] == -1)][f"{tagger}_Eta"] ,bins = 100 , density = True , histtype = "stepfilled" ,range=(df_TagParticles[f"{tagger}_Eta"].min(),df_TagParticles[f"{tagger}_Eta"].max()), color = "green" , alpha=0.5, label = f"Tag. dec: b")
    plt.hist(df_TagParticles.loc[(df_TagParticles[f"{tagger}_TagDec"] == 1)][f"{tagger}_Eta"] ,bins = 100 , density = True , histtype = "stepfilled" ,range=(df_TagParticles[f"{tagger}_Eta"].min(),df_TagParticles[f"{tagger}_Eta"].max()), color = "orange" , alpha=0.5, label = f"Tag. dec: anti-b")

    plt.grid()
    plt.xlabel(r"$\eta$",fontsize=24)
    plt.ylabel("Normalized number of tracks", fontsize=24)
    plt.legend(loc = "best", title = f'{len(df_TagParticles[(df_TagParticles[f"{tagger}_TagDec"] == -1)|(df_TagParticles[f"{tagger}_TagDec"] == 1)])} tagged events')
    plt.title(f"{tagger} mistag", fontsize=24)
    plot_name = f'{plotPath}/tagDec.pdf'
    print(f'Tagging decision plot saved at {plot_name}')
    plt.savefig(f"{plot_name}")
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Add tagging decision and mistag',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--to_tag', help='Files with applied to which tagging information is to be added', type=str)
    parser.add_argument('--config', help='', type=str, default='logit')
    parser.add_argument('--link', help='Link function used for calibration', type=str, default='logit', choices=('mistag','logit'))
    parser.add_argument('--taggedData', help='Name of data (tagged data)', type=str)
    parser.add_argument('--model', help='Path to where the NN models are saved up to cut type', type=str)
    parser.add_argument('--decayType', help='Event decay for calibration', type=str)
    parser.add_argument('--tagger', help='Tagger type', type=str, choices=('OSKaon', 'SSKaon', 'OSMuon', 'OSElectron', 'SSPion', 'SSProton')) # add all the possible taggers
    parser.add_argument('--treename', help='Tree name of the raw ntuples', type=str, default='DecayTree')
    parser.add_argument('--features', help='Input features used for NN training',) 
    parser.add_argument('--seed', help='Seed for reproducibility', type=int, default=42)
    parser.add_argument('--scaler', help='Path to the scaler', type=str)
    parser.add_argument('--transformer', help='Path to the transformer', type=str)
    parser.add_argument('--data_type', help='Type of data: Data or MC', type=str, choices=('Data', 'MC'))
    parser.add_argument('--repo', help="Path to repository")
    parser.add_argument('--benchmark_version', help='Version of benchmark models to use if applicable', type=str,)
    parser.add_argument('--domain_adapted', help='If the model is domain adapted', action='store_true') 
    parser.add_argument('--calibration', help='Path to the calibration json file', type=str)
    parser.add_argument('--reference_ft_variables', help='Path to yaml file containing the features used as reference. I.E. V0 and V1 classical taggers as well as IFT.', type=str, default='configs/reference_ft_variables.txt')
    cfg = parser.parse_args()
    pprint(cfg)

    features = pyTrain.get_features(tagger=cfg.tagger, yaml_file=cfg.features, repo_path=cfg.repo)

    loading_variables = features +  ['B_Tr_T_Charge','selected', 
                                    'RUNNUMBER', 'EVENTNUMBER', 'file_id', 
                                    'label', f'{cfg.tagger}_TagDec', 'B_ID',
                                    get_mass_label(cfg.decayType), 'B_TAU', 
                                    'B_TAUERR', 'candidate_index']

    if cfg.data_type == 'Data':
        loading_variables += ['signal_weights']
    else:
        loading_variables += ['B_TRUEID']

    with open('configs/daughter_kinematics.yaml', 'r') as f:
        daughter_kinematics = yaml.safe_load(f)
        loading_variables += daughter_kinematics[cfg.decayType]

    with open(cfg.reference_ft_variables, 'r') as f:
        reference_ft_variables = f.read().splitlines()
        reference_ft_variables = [var for var in reference_ft_variables if not var.startswith('#')]
    loading_variables += reference_ft_variables
    
    loading_variables = np.unique(loading_variables).tolist()
    print(f"The features used are: {features}")


    # Load YAML configuration file
    with open(cfg.config, 'r') as file:
        config = yaml.safe_load(file)

    if cfg.benchmark_version is None:
        arch_location=join(cfg.repo, 'NNarchitectures')
    else:
        arch_location=join(cfg.repo, 'benchmark_tagger', cfg.benchmark_version, cfg.tagger)

    bestModel = NeuralNetwork(features=features, architecture=get_architecture(config), seed=cfg.seed, optimizer_kwargs={"lr" : config['learning_rate']}, arch_location=arch_location)

    if not cfg.domain_adapted:
        bestModel = pyTrain.load_model(model=bestModel, target_path=os.path.dirname(cfg.model))
    else:
        bestModel = pyTrain.load_model_without_domain_classifier(model=bestModel, target_path=os.path.dirname(cfg.model))

    bestModel.eval()

    print(f"Model preprocessor {bestModel.preprocess}")

    ## Data loading
    with uproot.open("{}".format(cfg.to_tag)) as f:
        test_df = f[cfg.treename].arrays(loading_variables, library="pd")    

    test_df['event_entry'] = test_df['file_id'].astype(str) + "_" + test_df['RUNNUMBER'].astype(str) + "_" + test_df['EVENTNUMBER'].astype(str)
    # Data pre-processing 
    scalerPath = cfg.scaler
    transformerPath = cfg.transformer


    test_dataset = inputDataset(df=test_df[features+['label']])
    if cfg.benchmark_version is None:
        print(f"Scaler and transformer found at {scalerPath} and {transformerPath}, using them for scaling and transforming the data")

        test_dataset.scale(test=True, scalerPath=scalerPath, transformerPath=transformerPath)
    test_dl = DataLoader(test_dataset, batch_size = 1024, shuffle=False)

    print('Adding tagging decision')

    evaluation = bestModel.evaluate_model(test_dl)

    test_df[f'{cfg.tagger}_Eta'] = 1 - evaluation[0] # bestModel.evaluate_model returns predicted probabilities for label 1, true values


    print(evaluation)

    # Assign tagging decision = 0 for tracks that don't pass the pre-selection
    test_df.loc[test_df.selected == 0, f"{cfg.tagger}_TagDec"] = 0  # classic
    test_df.loc[test_df.selected == 0, f"{cfg.tagger}_Eta"] = 0.5  # classic
    test_df = test_df.sort_values(by = ['selected',f'{cfg.tagger}_Eta'] , ascending = [False,True]).groupby(['event_entry']).first().reset_index()

    save_vars = ['RUNNUMBER', 'EVENTNUMBER','file_id', 'selected',  f'{cfg.tagger}_TagDec', f'{cfg.tagger}_Eta', "B_ID", get_mass_label(cfg.decayType), "B_TAU", "B_TAUERR", 'candidate_index'] + reference_ft_variables

    # Aplly calibration to get omegas
    if cfg.calibration is not None:
        mode=cfg.decayType[:2]

        tau_ps = None
        if mode != "Bu":
            tau_ps = test_df["B_TAU"].values
        
        weights = None
        if cfg.data_type == 'Data':
            weights = test_df['signal_weights'].values

        tagger = ft.apply_tagger.TargetTagger(cfg.tagger, 
                                            eta_data=test_df[f"{cfg.tagger}_Eta"].values, 
                                            dec_data=test_df[f"{cfg.tagger}_TagDec"].values, 
                                            B_ID=test_df["B_ID"].values, 
                                            mode = mode, 
                                            tau_ps=tau_ps, 
                                            weight=weights)
        tagger.load(cfg.calibration, tagger_name = cfg.tagger, style='delta')
        tagger.apply()
        tagger_df = tagger.get_dataframe('all')
        print('Calibrated tagging information')
        print(tagger_df.head())
        test_df[f"{cfg.tagger}_CDEC"] = tagger_df[f"{cfg.tagger}_CDEC"].values
        test_df[f"{cfg.tagger}_OMEGA"] = tagger_df[f"{cfg.tagger}_OMEGA"].values
        # test_df[f"{cfg.tagger}_OMEGA_ERR"] = tagger_df[f"{cfg.tagger}_OMEGA_ERR"].values


        # Take only tagging track with best mistag

        print('Value counts of TAGDEC:')
        print(test_df[f'{cfg.tagger}_TagDec'].value_counts())
        print('Value counts of CDEC:')
        print(test_df[f'{cfg.tagger}_CDEC'].value_counts())
        print(f"Tagging efficiency: {len(test_df[test_df[f'{cfg.tagger}_TagDec'] != 0]) / len(test_df)}")
        print(f"Calibrated Tagging efficiency: {len(test_df[test_df[f'{cfg.tagger}_CDEC'] != 0]) / len(test_df)}")
        save_vars += [f"{cfg.tagger}_CDEC", f"{cfg.tagger}_OMEGA", ]
    
    # Save the selected tracks into NTuples
    # f"{cfg.tagger}_OMEGA_ERR",
    os.makedirs(os.path.dirname(cfg.taggedData), exist_ok=True)
    if cfg.data_type == 'Data':
        save_vars += ['signal_weights']
    else:
        save_vars += ['B_TRUEID']
    save_vars += daughter_kinematics[cfg.decayType]
    compression = uproot.ZSTD(9)  
    with uproot.recreate(f"{cfg.taggedData}", compression=compression) as file:
        file["DecayTree"] = test_df[save_vars]
        
    print(f'File created at {cfg.taggedData}')
