# -*- coding: utf-8 -*-
"""
@Time ： 2024/2/29
@Auth ： shenlongchen
@Description : ImmuScope-EL use all MA (EL) and SA (EL) data to train for antigen presentation prediction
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



def get_data_loader(data_cnf, mhc_name_seq, model_cnf):
    path_sa, path_ma = data_cnf['train_sa'], data_cnf['train_ma']
    # train_ratio defaults to 0.9. Passing 0.1 here trained on a tenth of the SA data and left
    # the other 85% as the test split (create_splits_train_valid_test gives test whatever is
    # left over after train and valid, so test_ratio below is not what sizes it).
    train_idx, valid_idx, test_idx = create_splits_train_valid_test(path_sa, valid_ratio=0.05,
                                                                    test_ratio=0.05, seed=model_cnf['seed'])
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
        SinInstanceBag(path_sa, mhc_name_seq, indices=test_idx), batch_size=model_cnf['test']['batch_size'])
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


def train_one_model(model_id, data_cnf_path, model_cnf_path, device_str):
    """Train and evaluate a single model_id, and return its test-set predictions.

    Everything a model needs is keyed on model_id -- its checkpoint, its pseudo-label HDF5
    file and its result files -- so models are independent and this can be called in its own
    process. The configs are passed as paths and reloaded here rather than passed as objects,
    because a spawned worker starts from a fresh interpreter.
    """
    logger, data_cnf, model_cnf = load_config_and_setup_logging(
        data_cnf=data_cnf_path, model_cnf=model_cnf_path,
        logger_name=f'ImmuScope-{model_id}', log_suffix=f'-{model_id}')
    device = torch.device(device_str)
    model_name = model_cnf["name"]
    model_path = Path(os.path.join(Path(model_cnf['path']), 'EL', f'{model_name}.pt'))

    mhc_name_seq = get_mhc_name_seq(data_cnf['mhc_seq'])

    res_path = Path(data_cnf['results']) / f'{model_name}'
    res_path.mkdir(parents=True, exist_ok=True)

    logger.info(f'------------- Start training model_id: {model_id} - device: {device} ------------')
    path_ = model_path.with_stem(f'{model_path.stem}-{model_id}')

    loader = get_data_loader(data_cnf, mhc_name_seq, model_cnf)

    train_path_ms = Path(os.path.join(data_cnf["dataset_ms"], f"{model_name}_{model_id}_train.h5"))
    res_path_with_id = Path(res_path, f'{model_name}-{model_id}')

    trainer = Trainer(ImmuScope, model_path=path_, device=device, logger=logger, **model_cnf['model'])

    train_loader, valid_loader, test_loader, test_loader_ma_pos = loader
    trainer.train_immuscope_el(train_loader, valid_loader, test_loader, test_loader_ma_pos, train_path_ms,
                               res_path=res_path_with_id, **model_cnf['train'])

    pred_instances, pred_bags, labels, mhc_names = test_immuscope_el_with_loader(trainer, test_loader)
    output_res(mhc_names, labels, pred_instances, res_path_with_id, logger=logger)

    logger.info(f'------------- Finish training model_id: {model_id} ------------\n')
    return np.array(pred_instances), np.array(labels), np.array(mhc_names)


def assign_devices(n_tasks):
    """One device string per task, dealt round-robin over the visible GPUs."""
    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        return ['cpu'] * n_tasks
    return [f'cuda:{i % n_gpu}' for i in range(n_tasks)]


@click.command()
@click.option('-d', '--data-cnf', type=click.Path(exists=True), default="configs/data.yaml")
@click.option('-m', '--model-cnf', type=click.Path(exists=True), default="configs/ImmuScope-EL.yaml")
@click.option('-s', '--start-id', default=0)
@click.option('-n', '--num_models', default=10)
@click.option('-j', '--jobs', default=1,
              help='Train this many models concurrently, one process each, dealt round-robin '
                   'over the visible GPUs. 1 (the default) is the original serial behaviour. '
                   'The models are independent, so this is pure throughput, but each process '
                   'holds its own copy of the datasets, so memory scales with it. On one GPU, '
                   'concurrent processes only help with the CUDA MPS daemon running '
                   '(nvidia-cuda-mps-control -d); without it their kernels time-slice instead '
                   'of overlapping and there is almost nothing to gain.')
def main(data_cnf, model_cnf, start_id, num_models, jobs):
    data_cnf_path, model_cnf_path = data_cnf, model_cnf
    logger, data_cnf, model_cnf = load_config_and_setup_logging(data_cnf=data_cnf, model_cnf=model_cnf)
    model_name = model_cnf["name"]

    res_path = Path(data_cnf['results']) / f'{model_name}'
    res_path.mkdir(parents=True, exist_ok=True)

    model_ids = list(range(start_id, start_id + num_models))
    jobs = max(1, min(jobs, len(model_ids)))
    tasks = [(model_id, data_cnf_path, model_cnf_path, device)
             for model_id, device in zip(model_ids, assign_devices(len(model_ids)))]

    if jobs == 1:
        results = [train_one_model(*task) for task in tasks]
    else:
        logger.info(f'Training {len(model_ids)} models, {jobs} at a time, '
                    f'over {torch.cuda.device_count()} GPU(s)')
        # 'spawn', not 'fork': a forked child inherits the parent's CUDA state and cannot
        # initialise its own. maxtasksperchild=1 gives every model a fresh process, so GPU
        # memory is released between models when jobs < num_models.
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=jobs, maxtasksperchild=1) as pool:
            results = pool.starmap(train_one_model, tasks)

    scores_all = [scores for scores, _, _ in results]
    labels_all = [labels for _, labels, _ in results]
    mhc_names = results[0][2]

    scores_test = np.mean(scores_all, axis=0)
    data_truth = np.mean(labels_all, axis=0)
    auc0_1_test, aupr_test, ppv_test = calculate_all_metrics(data_truth, scores_test)
    logger.info("All Mean Test: AUC0_1: {:.4f} - AUPR: {:.4f} - PPV: {:.4f}".format(
        auc0_1_test, aupr_test, ppv_test))
    logger.info(f'Finish test ---------------------------------- {model_ids[-1]}')
    res_path_final = Path.joinpath(res_path, f'results_{model_name}_avg')
    output_res(mhc_names, data_truth, scores_test, res_path_final, logger=logger)


if __name__ == '__main__':
    main()
