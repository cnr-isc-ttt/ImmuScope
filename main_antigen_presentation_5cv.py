# -*- coding: utf-8 -*-
"""
@Time ： 2024/2/29
@Auth ： shenlongchen
"""
import os

# Honour CUDA_VISIBLE_DEVICES from the environment; "0" only when it is unset, which
# keeps the previous behaviour as the default. Needed to run several models at once on
# a multi-GPU box, since this has to be set before torch initialises CUDA.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import multiprocessing

import click
from torch.utils.data.dataloader import DataLoader
from ImmuScope.datasets.datasets import MABags, SinInstanceBag
from ImmuScope.models.trainer_el import Trainer
from ImmuScope.models.ImmuScope import ImmuScope
from ImmuScope.utils.data_utils import *
from ImmuScope.utils.utils import *


def get_data_loader(data_cnf, mhc_name_seq, model_cnf, cv_):
    path_sa = data_cnf['5cv_sa'].replace('_.h5', f'_{cv_}_train.h5')
    path_ma = data_cnf['5cv_ma'].replace('_.h5', f'_{cv_}_train.h5')
    test_path = data_cnf['5cv_sa'].replace('_.h5', f'_{cv_}_test.h5')
    # split train data into train and valid
    train_idx, valid_idx = create_splits(path_sa, split_ratio=0.1, seed=model_cnf['seed'])
    train_loader_sa = DataLoader(
        SinInstanceBag(path_sa, mhc_name_seq, indices=train_idx),
        batch_size=model_cnf['train']['batch_size'] * 10, shuffle=True, drop_last=True)
    train_loader_ma = DataLoader(
        MABags(path_ma, mhc_name_seq, model_cnf['model']['bag_size']),
        batch_size=model_cnf['train']['batch_size'], shuffle=True, drop_last=True)
    train_loader = [train_loader_sa, train_loader_ma]

    valid_loader = DataLoader(
        SinInstanceBag(path_sa, mhc_name_seq, indices=valid_idx), batch_size=model_cnf['valid']['batch_size'])

    test_loader = DataLoader(
        SinInstanceBag(test_path, mhc_name_seq, indices=None), batch_size=model_cnf['test']['batch_size'])
    # select only positive instances
    test_loader_ma_pos = DataLoader(
        MABags(path_ma, mhc_name_seq, model_cnf['model']['bag_size'], onlyPositive=True),
        batch_size=model_cnf['test']['batch_size'])
    return train_loader, valid_loader, test_loader, test_loader_ma_pos


def test_immuscope_el(trainer, model_cnf, test_path, mhc_name_seq):
    test_loader = DataLoader(SinInstanceBag(test_path, mhc_name_seq, indices=None),
                             batch_size=model_cnf['test']['batch_size'])
    pred_instances, pred_bags, _ = trainer.predict(test_loader)
    return pred_instances, pred_bags, test_loader.dataset.labels, test_loader.dataset.mhc_names


def test_immuscope_el_with_loader(trainer, test_loader):
    pred_instances, pred_bags, _ = trainer.predict(test_loader)
    return (pred_instances, pred_bags, test_loader.dataset.labels[test_loader.dataset.indices],
            test_loader.dataset.mhc_names[test_loader.dataset.indices])


def train_one_fold(model_id, cv_, data_cnf_path, model_cnf_path, device_str, stdout_path=None):
    """Train and evaluate one (model_id, fold) pair, and return its test-fold predictions.

    Every pair is independent -- its own checkpoint (-{id}-CV{cv}), its own pseudo-label HDF5
    file and its own result files -- so this can run in its own process. The configs are passed
    as paths and reloaded here rather than passed as objects, because a spawned worker starts
    from a fresh interpreter. stdout_path, when given, is redirected to before anything else.
    """
    if stdout_path is not None:
        redirect_stdio(Path(stdout_path))
    logger, data_cnf, model_cnf = load_config_and_setup_logging(
        data_cnf=data_cnf_path, model_cnf=model_cnf_path,
        logger_name=f'ImmuScope-{model_id}-cv{cv_}', log_suffix=f'-{model_id}-cv{cv_}')
    device = torch.device(device_str)
    model_name = model_cnf["name"]
    model_path = Path(os.path.join(Path(model_cnf['path']), 'EL', f'{model_name}.pt'))

    mhc_name_seq = get_mhc_name_seq(data_cnf['mhc_seq'])

    res_path = Path(data_cnf['results']) / f'{model_name}'
    res_path.mkdir(parents=True, exist_ok=True)

    logger.info(f'------------- Start training model_id: {model_id} - cv: {cv_} - device: {device} ------------')

    path_ = model_path.with_stem(f'{model_path.stem}-{model_id}-CV{cv_}')

    loader = get_data_loader(data_cnf, mhc_name_seq, model_cnf, cv_)

    train_path_ms = Path(os.path.join(data_cnf["dataset_ms"], f"{model_name}_{model_id}_cv{cv_}_train.h5"))
    res_path_5cv = Path(res_path, f'{model_name}-5CV-{model_id}-cv{cv_}')

    trainer = Trainer(ImmuScope, model_path=path_, device=device, logger=logger, **model_cnf['model'])

    train_loader, valid_loader, test_loader, test_loader_ma_pos = loader
    trainer.train_immuscope_el(train_loader, valid_loader, test_loader, test_loader_ma_pos, train_path_ms,
                               res_path=res_path_5cv, **model_cnf['train'])

    pred_instances, pred_bags, labels, mhc_names = test_immuscope_el_with_loader(trainer, test_loader)
    output_res(mhc_names, labels, pred_instances, res_path_5cv, logger=logger)

    logger.info(f'------------- Finish training model_id: {model_id} - cv: {cv_} ------------\n')
    return np.array(pred_instances), np.array(labels), np.array(mhc_names)


@click.command()
@click.option('-d', '--data-cnf', type=click.Path(exists=True), default="configs/data.yaml")
@click.option('-m', '--model-cnf', type=click.Path(exists=True), default="configs/ImmuScope-EL.yaml")
@click.option('-s', '--start-id', default=0)
@click.option('-n', '--num_models', default=10)
@click.option('-j', '--jobs', default=1,
              help='Train this many (model_id, fold) pairs concurrently, one process each, '
                   'dealt round-robin over the visible GPUs. 1 (the default) is the original '
                   'serial behaviour. A run has num_models x 5 independent pairs, so even '
                   '-n 1 offers five. Each process holds its own copy of its fold, so memory '
                   'scales with it. On one GPU, concurrent processes only help with the CUDA '
                   'MPS daemon running (nvidia-cuda-mps-control -d); without it their kernels '
                   'time-slice instead of overlapping.')
def main(data_cnf, model_cnf, start_id, num_models, jobs):
    data_cnf_path, model_cnf_path = data_cnf, model_cnf
    logger, data_cnf, model_cnf = load_config_and_setup_logging(data_cnf=data_cnf, model_cnf=model_cnf)
    model_name = model_cnf["name"]
    res_path = Path(data_cnf['results']) / f'{model_name}'
    res_path.mkdir(parents=True, exist_ok=True)

    model_ids = list(range(start_id, start_id + num_models))
    # One task per (model_id, fold). Flat round-robin over the GPUs balances best; it does mean
    # a model's five folds are spread across devices, so their timings are not comparable when
    # the GPUs are unequally loaded.
    pairs = [(model_id, cv_) for model_id in model_ids for cv_ in range(5)]
    jobs = max(1, min(jobs, len(pairs)))
    stdout_dir = Path(data_cnf['logs']) / 'stdout'
    tasks = [(model_id, cv_, data_cnf_path, model_cnf_path, device,
              str(stdout_dir / f'{model_name}-5CV-{model_id}-cv{cv_}.out') if jobs > 1 else None)
             for (model_id, cv_), device in zip(pairs, assign_devices(len(pairs)))]

    if jobs == 1:
        results = [train_one_fold(*task) for task in tasks]
    else:
        logger.info(f'Training {len(model_ids)} models x 5 folds = {len(pairs)} runs, '
                    f'{jobs} at a time, over {torch.cuda.device_count()} GPU(s); '
                    f'per-run output in {stdout_dir}/')
        # 'spawn', not 'fork': a forked child inherits the parent's CUDA state and cannot
        # initialise its own. maxtasksperchild=1 gives every run a fresh process, so GPU
        # memory is released between runs when jobs < len(pairs).
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=jobs, maxtasksperchild=1) as pool:
            results = pool.starmap(train_one_fold, tasks)

    # starmap preserves task order, so results arrive grouped by model_id with the five folds
    # in order 0..4 -- which is what the pooled vector requires, since the folds partition the
    # dataset and are concatenated, not averaged.
    all_models_scores, all_models_labels = [], []
    for i, model_id in enumerate(model_ids):
        folds = results[i * 5:(i + 1) * 5]
        all_models_scores.append(np.concatenate([f[0] for f in folds]))
        all_models_labels.append(np.concatenate([f[1] for f in folds]))
        mhc_groups_all = np.concatenate([f[2] for f in folds])

        scores_test = np.mean(all_models_scores, axis=0)
        data_truth = np.mean(all_models_labels, axis=0)
        auc0_1_test, aupr_test, ppv_test = calculate_all_metrics(data_truth, scores_test)
        logger.info("All Mean Test: AUC0_1: {:.4f} - AUPR: {:.4f} - PPV: {:.4f}".format(
            auc0_1_test, aupr_test, ppv_test))
        logger.info(f'Finish test ---------------------------------- {model_id}')
        res_path_final = Path(res_path, f'{model_name}-5CV-{model_id}')
        output_res(mhc_groups_all, data_truth, scores_test, res_path_final, logger=logger)


if __name__ == '__main__':
    main()
