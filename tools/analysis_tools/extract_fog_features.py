#!/usr/bin/env python3
"""Extract RoI features for "Analysis of Fog-Induced Feature Shift" experiment.

Loads baseline and CIM (ours) checkpoints, runs on FOC dataset across three
fog densities (beta=0.005, 0.01, 0.02), extracts RoI features of car class
only, and saves .npy files for downstream t-SNE analysis.

Usage:
    python tools/analysis_tools/extract_fog_features.py \
        --baseline-config /path/to/baseline_config.py \
        --baseline-ckpt /path/to/baseline.pth \
        --cim-config /path/to/cim_config.py \
        --cim-ckpt /path/to/cim.pth \
        --out-dir ./analysis_results \
        --fog-img-prefixes 0.005/val/ 0.01/val/ 0.02/val/ \
        --samples-per-fog 500
"""

import os as _paper_os
import sys as _paper_sys
from pathlib import Path as _PaperPath
_paper_root = _PaperPath(__file__).resolve().parents[2]
_paper_sys.path.insert(0, str(_paper_root))
_paper_os.chdir(str(_paper_root))


import argparse
import os
import random
from copy import deepcopy
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.structures.bbox import bbox2roi


def parse_args():
    parser = argparse.ArgumentParser(
        description='Extract RoI features for fog-shift analysis')
    parser.add_argument(
        '--baseline-config', type=str, required=True,
        help='config file for baseline Faster R-CNN')
    parser.add_argument(
        '--baseline-ckpt', type=str, required=True,
        help='checkpoint for baseline model')
    parser.add_argument(
        '--cim-config', type=str, required=True,
        help='config file for CIM model (Decouple_Interve)')
    parser.add_argument(
        '--cim-ckpt', type=str, required=True,
        help='checkpoint for CIM model')
    parser.add_argument(
        '--out-dir', type=str, default='./analysis_results',
        help='output directory for .npy files')
    parser.add_argument(
        '--samples-per-fog', type=int, default=500,
        help='max RoI samples per fog density level')
    parser.add_argument(
        '--target-class', type=int, default=2,
        help='class id for car (Cityscapes: car=2)')
    parser.add_argument(
        '--fog-betas', nargs='+', type=float, default=[0.005, 0.01, 0.02],
        help='fog density beta values')
    parser.add_argument(
        '--fog-img-prefixes', nargs='+', type=str, default=["/data/qinhui/data/cityscapes/leftImg8bit_foggy_detach/0.005/val/",
                                                            "/data/qinhui/data/cityscapes/leftImg8bit_foggy_detach/0.01/val/",
                                                            "/data/qinhui/data/cityscapes/leftImg8bit_foggy_detach/0.02/val/"],
        help='image sub-prefixes for each fog level, e.g. 0.005/val/ 0.01/val/ 0.02/val/')
    parser.add_argument(
        '--seed', type=int, default=42,
        help='random seed for sampling')
    return parser.parse_args()


def build_per_fog_dataloader(cfg, fog_prefix):
    """Deep-copy the val_dataloader config and override data_prefix.img."""
    val_cfg = deepcopy(cfg.val_dataloader)
    # navigate to dataset (may be wrapped in RepeatDataset)
    ds_cfg = val_cfg['dataset']
    while 'dataset' in ds_cfg and isinstance(ds_cfg['dataset'], dict):
        ds_cfg = ds_cfg['dataset']
    old_prefix = ds_cfg.get('data_prefix', {}).get('img', '')
    # replace the rightmost path component with the fog prefix
    # simple approach: construct from data_root + fog_prefix
    ds_cfg['data_prefix'] = dict(img=fog_prefix)
    return Runner.build_dataloader(val_cfg)


def get_feats(model, inputs):
    """Extract backbone+FPN feature maps, handling both standard FasterRCNN
    and FasterRCNN_FG (which returns (feats, fg_mask, loss))."""
    result = model.extract_feat(inputs)
    if isinstance(result, tuple) and len(result) == 3:
        if isinstance(result[0], (tuple, list)):
            return result[0]
    return result


@torch.no_grad()
def extract_features(model, dataloader, target_class, fog_label,
                     max_samples, device, model_type='baseline'):
    """Extract RoI features for a single fog density level.

    Args:
        model: loaded MMDet model
        dataloader: per-fog dataloader
        target_class: class id to filter (e.g. 2 for car)
        fog_label: float, fog density beta value
        max_samples: max RoI samples to collect
        device: torch device
        model_type: 'baseline' (save shared_fcs X) or 'cim' (save X_u)

    Returns:
        features: list of numpy arrays [D]
    """
    bbox_head = model.roi_head.bbox_head
    features = []

    desc = f'Extracting {model_type} (beta={fog_label})'
    pbar = tqdm(total=max_samples, desc=desc)
    for batch in dataloader:
        if len(features) >= max_samples:
            break

        batch = model.data_preprocessor(batch, training=False)
        inputs = batch['inputs']
        data_samples = batch['data_samples']

        feats = get_feats(model, inputs)

        for batch_index, sample in enumerate(data_samples):
            if len(features) >= max_samples:
                break

            gt = sample.gt_instances
            if gt is None or len(gt) == 0:
                continue

            labels = gt.labels.to(device)
            bboxes = gt.bboxes.to(device)

            car_mask = (labels == target_class)
            if not car_mask.any():
                continue

            car_bboxes = bboxes[car_mask]
            rois = bbox2roi([car_bboxes])
            rois[:, 0] = batch_index

            roi_feats = model.roi_head.bbox_roi_extractor(
                feats[:model.roi_head.bbox_roi_extractor.num_inputs],
                rois
            )

            x = roi_feats
            if getattr(bbox_head, 'with_avg_pool', False):
                x = bbox_head.avg_pool(x)
            x = x.flatten(1)

            for fc in bbox_head.shared_fcs:
                x = fc(x)
                if hasattr(bbox_head, 'relu'):
                    x = bbox_head.relu(x)

            if model_type == 'baseline':
                out = x
            else:
                # CIM: compute X_u = fc_xu(X) + fc_mu(M) + fc_su(S)
                s = bbox_head.compute_causal_feature(x)
                m = bbox_head.compute_mediator(x)
                out = (bbox_head.fc_xu(x) + bbox_head.fc_mu(m) + bbox_head.fc_su(s))

            for i in range(out.shape[0]):
                if len(features) < max_samples:
                    features.append(out[i].cpu().numpy())
                    pbar.update(1)
                else:
                    break

    pbar.close()
    print(f'  beta={fog_label}: collected {len(features)} samples')
    return features


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    fog_betas = args.fog_betas
    samples_per_fog = args.samples_per_fog
    fog_prefixes = args.fog_img_prefixes
    if not fog_prefixes:
        # default: derive from fog betas (assume data_prefix is parent)
        fog_prefixes = [f'{b}/val/' for b in fog_betas]

    assert len(fog_prefixes) == len(fog_betas), \
        f'--fog-img-prefixes ({len(fog_prefixes)}) must match --fog-betas ({len(fog_betas)})'

    # ---------- build baseline model ----------
    print('Loading baseline model...')
    cfg_base = Config.fromfile(args.baseline_config)
    cfg_base.work_dir = os.path.join(args.out_dir, 'tmp_base')
    cfg_base.load_from = args.baseline_ckpt
    runner_base = Runner.from_cfg(cfg_base)
    runner_base.load_or_resume()
    assert runner_base._has_loaded, "Baseline checkpoint was not loaded"
    model_base = runner_base.model
    model_base.eval()
    model_base.to(device)

    # ---------- build CIM model ----------
    print('Loading CIM model...')
    cfg_cim = Config.fromfile(args.cim_config)
    cfg_cim.work_dir = os.path.join(args.out_dir, 'tmp_cim')
    cfg_cim.load_from = args.cim_ckpt
    runner_cim = Runner.from_cfg(cfg_cim)
    runner_cim.load_or_resume()
    assert runner_cim._has_loaded, "CIM checkpoint was not loaded"
    model_cim = runner_cim.model
    model_cim.eval()
    model_cim.to(device)

    # ---------- extract per fog level ----------
    baseline_X = []
    ours_Xu = []
    fog_labels = []
    class_labels = []

    for beta, prefix in zip(fog_betas, fog_prefixes):
        # build separate dataloader for each fog level (from baseline config)
        dl = build_per_fog_dataloader(cfg_base, prefix)

        base_feats = extract_features(
            model_base, dl, args.target_class, beta,
            samples_per_fog, device, model_type='baseline')
        dl = build_per_fog_dataloader(cfg_base, prefix)  # re-create for fresh iterator
        cim_feats = extract_features(
            model_cim, dl, args.target_class, beta,
            samples_per_fog, device, model_type='cim')

        n = min(len(base_feats), len(cim_feats))
        if n < samples_per_fog:
            print(f'  WARNING: only {n}/{samples_per_fog} paired samples for beta={beta}')

        for i in range(n):
            baseline_X.append(base_feats[i])
            ours_Xu.append(cim_feats[i])
            fog_labels.append(beta)
            class_labels.append(args.target_class)

    baseline_X = np.stack(baseline_X, axis=0)
    ours_Xu = np.stack(ours_Xu, axis=0)
    fog_labels = np.array(fog_labels, dtype=np.float32)
    class_labels = np.array(class_labels, dtype=np.int32)

    print(f'\nBaseline X shape: {baseline_X.shape}')
    print(f'Ours X_u shape:  {ours_Xu.shape}')
    print(f'Fog labels: {fog_labels.shape}, unique: {np.unique(fog_labels)}')

    np.save(os.path.join(args.out_dir, 'baseline_X.npy'), baseline_X)
    np.save(os.path.join(args.out_dir, 'ours_Xu.npy'), ours_Xu)
    np.save(os.path.join(args.out_dir, 'fog_labels.npy'), fog_labels)
    np.save(os.path.join(args.out_dir, 'class_labels.npy'), class_labels)

    print(f'\nSaved to {args.out_dir}/')
    print('Done.')


if __name__ == '__main__':
    main()
