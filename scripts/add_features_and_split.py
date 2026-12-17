import numpy as np
import uproot
import pandas as pd
import awkward as ak
import os
import argparse
import datetime
from time import time
from tqdm import tqdm
from pprint import pprint
import yaml
# Local import
import scripts.pyTorchTraining as pyTrain
from scripts.adding_features import process_chunk, get_loading_vars
from scripts.split_train_val_test import ascii_histogram

'''
Combines adding_features.py and split_train_val_test.py:
reads the raw ntuple chunk by chunk, adds the features and writes every track directly into
the train, validation or test file. Nothing is held in memory beyond one chunk.

To keep all tracks of an event in the same fold, the fold is decided per event before the
chunked processing starts: a light pre-pass reads only the scalar event identifiers of every
candidate, keeps one random candidate per event (multiplicity removal) and splits the events
with pyTrain.splitByEvent. The chunked pass then only looks up the fold of each candidate.
'''

PURPOSES = ['train', 'validation', 'test']


def get_file_id(raw):
    file_id = os.path.basename(raw)[:-5]
    if file_id[-7:-2] == '.data':
        file_id = file_id[:-7]
    else:
        file_id = file_id[:-3]
    return int(file_id)


def assign_folds(raw, treename, data_type, abs_id, file_id, seed, train_val_split, do_train_split):
    '''Returns an array with the fold (0: train, 1: validation, 2: test) of every candidate
    (entry) in the raw file, -1 for candidates which are not kept.'''
    id_branches = ['RUNNUMBER', 'EVENTNUMBER']
    if data_type == 'MC':
        id_branches.append('B_TRUEID')
    with uproot.open(raw) as f:
        ids = f[treename].arrays(id_branches, library='pd')
    n_candidates = len(ids)
    ids['candidate_index'] = np.arange(n_candidates)

    if data_type == 'MC':
        # Same truth matching as in the chunked pass, so that only matched candidates can be chosen
        ids = ids[np.abs(ids['B_TRUEID']) == abs_id]

    ids['event_entry'] = str(file_id) + '_' + ids['RUNNUMBER'].astype(str) + '_' + ids['EVENTNUMBER'].astype(str)

    # Drop multiplicity candidates before splitting: keep one random candidate per event
    ids = ids.sample(frac=1, random_state=seed)
    candidates = ids.groupby('event_entry', sort=False).first().reset_index(drop=False)
    print(f'Candidates in file: {n_candidates}, kept after multiplicity removal: {len(candidates)}', flush=True)

    folds = pyTrain.splitByEvent(df=candidates, seed=seed, train_val_split=train_val_split, do_train_split=do_train_split)
    candidate_fold = np.full(n_candidates, -1, dtype=np.int8)
    for fold, fold_df in enumerate(folds):
        candidate_fold[fold_df['candidate_index'].to_numpy()] = fold
        print(f'{PURPOSES[fold]}: {len(fold_df)} events assigned', flush=True)
    return candidate_fold


def print_fold_summary(purpose, tracks_per_event):
    print(f'{purpose} split: {len(tracks_per_event)} events, {np.sum(tracks_per_event)} tracks', flush=True)
    if len(tracks_per_event) == 0:
        return
    mean_tracks_per_event = np.mean(tracks_per_event)
    stdev_tracks_per_event = np.std(tracks_per_event)
    print(f'minimum tracks per event: {np.min(tracks_per_event):.0f}')
    print(f'mean tracks per event: {mean_tracks_per_event:.2f} +/- {stdev_tracks_per_event:.2f} ({stdev_tracks_per_event/mean_tracks_per_event*100:.2f}% relative standard deviation)')
    print(f'median tracks per event: {np.median(tracks_per_event):.0f}')
    print(f'maximum tracks per event: {np.max(tracks_per_event):.0f}')
    print('\n')
    ascii_histogram(tracks_per_event, bins=14)
    print('\n\n', flush=True)


if __name__ == '__main__':
    start_script_time = time()

    parser = argparse.ArgumentParser(
        description='Add features used to select tracks and to train, and split the sample by event into training, validation and test sets',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--raw', help='Raw file', type=str)
    parser.add_argument('--train', help='Output file of the training split', type=str)
    parser.add_argument('--validation', help='Output file of the validation split', type=str)
    parser.add_argument('--test', help='Output file of the test split', type=str)
    parser.add_argument('--evtType', help='Decay which is being used', type=str, choices=('Bs2DsPi', 'Bd2JpsiKst', 'Bu2JpsiK', 'Bd2DmPi', 'Bs2JpsiPhi'))
    parser.add_argument('--treename', help='Tree name of the raw ntuples', type=str, default='DecayTree')
    parser.add_argument('--batch_size', help='Number of candidates to process at a time', type=int, default=2500)
    parser.add_argument('--data_type', help='Type of data (MC or Data)', type=str, choices=('MC', 'Data'))
    parser.add_argument('--seed', help='Random seed', default=45, type=int)
    parser.add_argument('--config', help='Config yaml containing the train_val_split', type=str, default='configs/hyperpar_intervals.yaml')
    parser.add_argument('--loading_features', help='Path to file containing all features to load', type=str)
    parser.add_argument('--signal_class_features', help='Path to yaml file containing the features used by the signal classifier', type=str)
    parser.add_argument('--classic_selection_features', help='Path to yaml file containing the features used by the classical selection', type=str)
    parser.add_argument('--reference_ft_variables', help='Path to yaml file containing the features used as reference. I.E. V0 and V1 classical taggers as well as IFT.', type=str, default='configs/reference_ft_variables.txt')
    parser.add_argument('--daughter_kinematics', help='Path to yaml file containing the kinematics features used to analyise if daughter particles are in the tagging tracks', type=str, default='configs/daughter_kinematics.yaml')
    cfg = parser.parse_args()
    pprint(cfg)

    with open(cfg.config, 'r') as file:
        config = yaml.safe_load(file)

    abs_id_map = {'Bs2DsPi': 531, 'Bd2JpsiKst': 511, 'Bu2JpsiK': 521, 'Bd2DmPi': 511, 'Bs2JpsiPhi': 531}
    abs_id = abs_id_map[cfg.evtType]
    file_id = get_file_id(cfg.raw)
    # Measured Bs data cannot be used for training -> train split is absorbed into the test split
    do_train_split = not (cfg.evtType[:2] == 'Bs' and cfg.data_type == 'Data')

    loading_variables = get_loading_vars(cfg.evtType, cfg.data_type, cfg.loading_features, cfg.signal_class_features,
                                         cfg.classic_selection_features, cfg.reference_ft_variables, cfg.daughter_kinematics)
    print(f'Loading variables: {loading_variables}')

    # Pre-pass: decide the fold of every event
    print(f'Assigning events to folds for: {cfg.raw}', flush=True)
    candidate_fold = assign_folds(cfg.raw, cfg.treename, cfg.data_type, abs_id, file_id, cfg.seed,
                                  config['-train_val_split'], do_train_split)
    tracks_per_candidate = np.zeros(len(candidate_fold), dtype=np.int64)

    # Chunked pass: add features and write each track to the fold of its event
    print('Started processing')
    output_paths = [cfg.train, cfg.validation, cfg.test]
    temp_paths = [p.replace('.root', '_temp.root') for p in output_paths]
    for p in output_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)

    compression = uproot.ZSTD(9)
    fouts = [uproot.recreate(p, compression=compression) for p in temp_paths]
    branch_types = None
    candidate_offset = 0

    chunk_iter = uproot.iterate({cfg.raw: cfg.treename}, filter_name=loading_variables, library='ak', step_size=cfg.batch_size)
    for i, chunk in enumerate(tqdm(chunk_iter, desc='Processing chunks')):
        candidate_index = np.arange(len(chunk)) + candidate_offset
        candidate_offset += len(chunk)
        chunk['candidate_index'] = candidate_index

        # Drop the candidates removed by the multiplicity selection before flattening to tracks
        chunk = chunk[candidate_fold[candidate_index] >= 0]
        if len(chunk) == 0:
            continue
        chunk = ak.to_dataframe(chunk)

        missing_cols = [col for col in loading_variables if col not in chunk.columns]
        if len(missing_cols) > 0:
            raise ValueError(f'Missing columns in chunk {i}: {missing_cols}')

        chunk.reset_index(drop=True, inplace=True)
        chunk.loc[:, 'file_id'] = file_id

        if cfg.data_type == 'Data':
            chunk = chunk[chunk['B_Tr_T_IsInTree'] != 1]
        else:
            chunk = chunk[np.abs(chunk['B_TRUEID']) == abs_id]
            chunk.reset_index(drop=True, inplace=True)
            chunk['B_Tr_T_absID'] = np.abs(chunk['B_Tr_T_TRUE_PARTICLE_ID'])

        chunk = process_chunk(chunk, cfg.evtType)
        if len(chunk) == 0:
            continue

        if branch_types is None:
            branch_types = {col: chunk[col].dtype for col in chunk.columns}
            print(list(branch_types))

        track_candidates = chunk['candidate_index'].to_numpy()
        tracks_per_candidate += np.bincount(track_candidates, minlength=len(tracks_per_candidate))
        track_fold = candidate_fold[track_candidates]
        for fold, fout in enumerate(fouts):
            fold_chunk = chunk[track_fold == fold]
            if len(fold_chunk) > 0:
                if 'DecayTree' not in fout:
                    fout.mktree('DecayTree', branch_types)
                fout['DecayTree'].extend({col: fold_chunk[col].to_numpy() for col in branch_types})

    if branch_types is None:
        raise ValueError(f'No tracks left after processing {cfg.raw}')

    # Folds without any track (e.g. train for Bs data) still get an empty tree
    for fout in fouts:
        if 'DecayTree' not in fout:
            fout.mktree('DecayTree', branch_types)
        fout.close()
    for temp_path, path in zip(temp_paths, output_paths):
        os.rename(temp_path, path)

    # Summary of the splits. One candidate per event, so tracks per candidate = tracks per event
    print(f'Total: {np.sum(tracks_per_candidate > 0)} events, {np.sum(tracks_per_candidate)} tracks', flush=True)
    for fold, purpose in enumerate(PURPOSES):
        tracks_per_event = tracks_per_candidate[(candidate_fold == fold) & (tracks_per_candidate > 0)]
        print_fold_summary(purpose, tracks_per_event)
        print(f'Saved {purpose} file to {output_paths[fold]}')

    print(f'Creation time: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'Time required: {time() - start_script_time:.2f} seconds')
