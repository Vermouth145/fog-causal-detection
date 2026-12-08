#!/usr/bin/env python3
# coding: utf-8
"""
Confounder dictionary extraction for MMDetection 3.3.0
(Using MMEngine Runner API)

This script builds:
- prototypes: dict[class_id] -> Tensor[K, D]
- proto_counts: dict[class_id] -> Tensor[K]   (cluster sizes, updated by EMA)
- class_counts: dict[class_id] -> total RoI count for the class
- proto_prior: Tensor[C*K] (flattened prototype-level prior P(Z))
- meta: info
"""

import os as _paper_os
import sys as _paper_sys
from pathlib import Path as _PaperPath
_paper_root = _PaperPath(__file__).resolve().parents[2]
_paper_sys.path.insert(0, str(_paper_root))
_paper_os.chdir(str(_paper_root))

import argparse
import torch
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from sklearn.cluster import KMeans

from mmengine.config import Config
from mmengine.runner import Runner, load_checkpoint
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox2roi


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
                        default='/data/qinhui/codes/mmdetection_baseline/ckpt/cityscapes'
                                '/foggy0.2/faster-rcnn_r50_fpn_1x_beta0.02_randomflip_repeat1_lr0.0025/faster-rcnn_r50_fpn_fog0.2_cityscapes.py')
    parser.add_argument('--checkpoint', type=str,
                        default='/data/qinhui/codes/mmdetection_baseline/ckpt/cityscapes/foggy0.2'
                                '/faster-rcnn_r50_fpn_1x_beta0.02_randomflip_repeat1_lr0.0025/epoch_3.pth')
    parser.add_argument('--out-file', default='/data/qinhui/codes/mmdetection/ckpt/foc_confounder_dict_k15_with_prior/'
                                              'confounder_dict_faster_r50_foc_0.02.pth')
    parser.add_argument('--max-images', type=int, default=None)
    parser.add_argument('--min-samples-per-class', type=int, default=5)
    parser.add_argument('--num-prototypes', type=int, default=15)
    parser.add_argument('--ema-momentum', type=float, default=0.99)
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--prior_temperature', type=float, default=1.0,
                        help='temperature for proto_prior softening; <1 sharpens differences')
    parser.add_argument('--prior_smooth_eps', type=float, default=1e-6,
                        help='small epsilon to avoid zero counts')
    return parser.parse_args()


def batch_inputs_to_tensor(inputs, device):
    """
    Convert batch['inputs'] to tensor [B,C,H,W] on device. Some robustness for different loader formats.
    """
    if isinstance(inputs, torch.Tensor):
        return inputs.to(device)

    if isinstance(inputs, (list, tuple)):
        if all(isinstance(x, torch.Tensor) for x in inputs):
            return torch.stack([x.to(device) for x in inputs], dim=0)

        tensors = []
        for x in inputs:
            if isinstance(x, torch.Tensor):
                tensors.append(x.to(device))
            elif isinstance(x, dict):
                for key in ('inputs', 'img', 'image'):
                    if key in x and isinstance(x[key], torch.Tensor):
                        tensors.append(x[key].to(device))
                        break
                else:
                    raise RuntimeError('batch element is dict but contains no tensor under keys inputs/img/image')
            else:
                tensors.append(torch.as_tensor(x).to(device))
        return torch.stack(tensors, dim=0)

    raise TypeError(f'Unsupported type for batch["inputs"]: {type(inputs)}')


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    if not cfg.get('work_dir', None):
        cfg.work_dir = './work_dirs/dic_extract'

    cfg.load_from = args.checkpoint

    # ---------------- build runner ----------------
    runner = Runner.from_cfg(cfg)
    model = runner.model
    model.eval()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    # get train dataloader
    dataloader = runner.train_dataloader

    features_by_class = defaultdict(list)
    class_total_counts = defaultdict(int)  # total RoI per class (for class prior)
    processed = 0

    # --------- Stage 1: collect RoI FC features per class -------------
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Extracting RoI features'):
            if args.max_images and processed >= args.max_images:
                break

            batch = model.data_preprocessor(batch, training=False)
            inputs = batch['inputs']
            data_samples = batch['data_samples']

            feats = model.extract_feat(inputs)

            # collect per-image RoIs
            bbox_list = []
            label_list = []
            for img_id, sample in enumerate(data_samples):
                gt_instances = sample.gt_instances
                if gt_instances is None or len(gt_instances) == 0:
                    continue

                gt_bboxes = gt_instances.bboxes.to(device)
                gt_labels = gt_instances.labels.to(device)

                bbox_list.append(gt_bboxes)
                label_list.append(gt_labels)

            if len(bbox_list) == 0:
                processed += len(data_samples)
                continue

            rois = bbox2roi(bbox_list)

            roi_feats = model.roi_head.bbox_roi_extractor(
                feats[:model.roi_head.bbox_roi_extractor.num_inputs],
                rois
            )  # => [N, C, H, W]

            bbox_head = model.roi_head.bbox_head

            # try to reuse bbox_head.shared_fcs to get fc features
            fc_feat = None
            if hasattr(bbox_head, 'shared_fcs') and getattr(bbox_head, 'shared_fcs') is not None:
                x = roi_feats
                if hasattr(bbox_head, 'avg_pool') and bbox_head.avg_pool is not None:
                    x = bbox_head.avg_pool(x)
                x = x.flatten(1)

                for layer in bbox_head.shared_fcs:
                    x = layer(x)
                    if hasattr(bbox_head, 'activation') and bbox_head.activation is not None:
                        x = bbox_head.activation(x)
                    elif hasattr(bbox_head, 'relu'):
                        x = bbox_head.relu(x)

                fc_feat = x  # [N, D]

            if fc_feat is None:
                # fallback: global avg pool then flatten
                fc_feat = roi_feats.mean(dim=(2, 3)).flatten(1)

            labels_cat = torch.cat(label_list, dim=0)
            assert fc_feat.shape[0] == labels_cat.shape[0]

            # append features
            for lbl, vec in zip(labels_cat.cpu().tolist(), fc_feat.cpu().numpy()):
                features_by_class[int(lbl)].append(vec)
                class_total_counts[int(lbl)] += 1

            processed += len(data_samples)

    # --------- Stage 2: per-class KMeans initialization -------------
    prototypes = {}
    proto_counts = {}
    K = args.num_prototypes

    for cls, feats in features_by_class.items():
        feats = np.stack(feats, axis=0)  # [N_cls, D]
        N_cls = feats.shape[0]
        if N_cls < max(args.min_samples_per_class, 1):
            # too few samples - skip building prototypes for this class
            continue

        # optional normalization before clustering
        if args.normalize:
            norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
            feats_for_k = feats / norms
        else:
            feats_for_k = feats

        kmeans = KMeans(
            n_clusters=min(K, feats_for_k.shape[0]),
            random_state=42,
            n_init=10
        )
        labels = kmeans.fit_predict(feats_for_k)

        centers = kmeans.cluster_centers_  # [k_eff, D]
        counts = np.bincount(labels, minlength=min(K, feats_for_k.shape[0]))  # [k_eff]

        # if actual clusters < K, pad centers and counts
        k_eff = centers.shape[0]
        if k_eff < K:
            D = centers.shape[1]
            centers_pad = np.zeros((K, D), dtype=centers.dtype)
            centers_pad[:k_eff] = centers
            centers = centers_pad
            counts_pad = np.zeros((K,), dtype=counts.dtype)
            counts_pad[:k_eff] = counts
            counts = counts_pad

        prototypes[cls] = torch.tensor(centers, dtype=torch.float32, device=device)  # [K, D]
        proto_counts[cls] = torch.tensor(counts, dtype=torch.float32, device=device)  # [K]

    # --------- Stage 3: EMA refine prototypes and accumulate proto_counts -------------
    momentum = args.ema_momentum

    with torch.no_grad():
        # re-create dataloader iterator to avoid exhaustion
        dataloader2 = runner.train_dataloader
        for batch in tqdm(dataloader2, desc='EMA Updating Prototypes'):
            batch = model.data_preprocessor(batch, training=False)
            inputs = batch['inputs']
            data_samples = batch['data_samples']

            feats = model.extract_feat(inputs)

            bbox_list, label_list = [], []
            for img_id, sample in enumerate(data_samples):
                gt = sample.gt_instances
                if gt is None or len(gt) == 0:
                    continue
                bbox_list.append(gt.bboxes.to(device))
                label_list.append(gt.labels.to(device))

            if len(bbox_list) == 0:
                continue

            rois = bbox2roi(bbox_list)
            roi_feats = model.roi_head.bbox_roi_extractor(
                feats[:model.roi_head.bbox_roi_extractor.num_inputs],
                rois
            )  # [M, C, H, W]

            bbox_head = model.roi_head.bbox_head

            x = roi_feats
            if hasattr(bbox_head, 'avg_pool') and bbox_head.avg_pool is not None:
                x = bbox_head.avg_pool(x)
            x = x.flatten(1)

            # pass through shared_fcs if available
            if hasattr(bbox_head, 'shared_fcs') and getattr(bbox_head, 'shared_fcs') is not None:
                for layer in bbox_head.shared_fcs:
                    x = layer(x)
                    if hasattr(bbox_head, 'relu'):
                        x = bbox_head.relu(x)

            labels = torch.cat(label_list, dim=0)

            for cls_t in torch.unique(labels):
                cls_i = int(cls_t.item())
                if cls_i not in prototypes:
                    continue

                mask = (labels == cls_i)
                feats_cls = x[mask]  # [m, D]
                if feats_cls.numel() == 0:
                    continue

                proto = prototypes[cls_i]  # [K, D]
                # compute cosine sim for assignment
                feats_norm = torch.nn.functional.normalize(feats_cls, dim=1)
                proto_norm = torch.nn.functional.normalize(proto, dim=1)

                sim = feats_norm @ proto_norm.t()  # [m, K]
                assign = sim.argmax(dim=1)  # [m]

                for k_idx in range(K):
                    idx_k = (assign == k_idx).nonzero(as_tuple=False).squeeze(1)
                    if idx_k.numel() == 0:
                        continue
                    feat_mean = feats_cls[idx_k].mean(dim=0)
                    # EMA update prototype
                    prototypes[cls_i][k_idx] = momentum * prototypes[cls_i][k_idx] + (1.0 - momentum) * feat_mean
                    proto_counts[cls_i][k_idx] += idx_k.numel()

    # --------- Stage 4: build class-level counts and proto-level prior P(Z) -------------
    # class_total_counts: from collection stage
    # ensure every class from 0..num_classes-1 has an entry (0 if missing)
    num_classes = model.roi_head.bbox_head.num_classes if hasattr(model.roi_head.bbox_head.num_classes, 'num_classes') else 8
    # derive class_total_counts as dict -> torch tensors
    class_counts = {}
    total_all = 0
    # use features_by_class lengths (these are integers)
    for cls_id in range(num_classes):
        cnt = int(len(features_by_class[cls_id])) if cls_id in features_by_class else 0
        class_counts[cls_id] = cnt
        total_all += cnt

    total_all = total_all if total_all > 0 else 1

    # Now construct prototype-level prior:
    # P(Y=c) = class_counts[c] / total_all
    # P(Z_{c,k} | Y=c) = proto_counts[c][k] / (sum_k proto_counts[c] + eps)
    # P(Z_{c,k}) = P(Y=c) * P(Z_{c,k} | Y=c)
    proto_prior_list = []
    # Also prepare saving dicts in cpu
    confounder_dict = {}
    proto_counts_dict = {}
    class_counts_dict = {}

    eps = args.prior_smooth_eps
    for cls in range(num_classes):
        if cls in prototypes:
            proto = prototypes[cls].cpu()  # [K, D]
            counts = proto_counts[cls].cpu()  # [K]
            sum_c = counts.sum().item()
            if sum_c <= 0:
                # fallback: uniform inside class
                inside_prior = torch.full((K,), 1.0 / float(K), dtype=torch.float32)
            else:
                inside_prior = (counts + eps) / (counts.sum() + eps * K)

            class_prior = float(class_counts[cls]) / float(total_all)
            # P(Z_{c,k}) = P(Y=c) * P(Z|Y=c)
            proto_prior_c = inside_prior * class_prior  # [K]
            proto_prior_list.append(proto_prior_c)  # list of [K]

            confounder_dict[cls] = proto  # [K, D]
            proto_counts_dict[cls] = counts  # [K]
            class_counts_dict[cls] = torch.tensor(class_counts[cls], dtype=torch.long)
        else:
            # class missing -> fill zeros
            confounder_dict[cls] = torch.zeros((K, 1), dtype=torch.float32)  # placeholder D=1 (consumer should be robust)
            proto_counts_dict[cls] = torch.zeros((K,), dtype=torch.float32)
            class_counts_dict[cls] = torch.tensor(0, dtype=torch.long)
            proto_prior_list.append(torch.zeros((K,), dtype=torch.float32))

    # flatten proto_prior_list into one vector of length C*K in class order
    proto_prior_flat = torch.cat(proto_prior_list, dim=0)  # [C*K]
    # normalize proto_prior_flat to sum to 1 (just in case)
    if proto_prior_flat.sum() > 0:
        proto_prior_flat = proto_prior_flat / (proto_prior_flat.sum() + eps)
    else:
        proto_prior_flat = torch.full_like(proto_prior_flat, 1.0 / float(proto_prior_flat.numel()))

    # Save final dict
    save_dict = dict(
        prototypes=confounder_dict,
        proto_counts=proto_counts_dict,
        class_counts=class_counts_dict,
        proto_prior=proto_prior_flat,
        meta=dict(
            num_prototypes=K,
            ema_momentum=args.ema_momentum,
            normalize=args.normalize
        )
    )

    torch.save(save_dict, args.out_file)
    print(f'[Done] saved prototypes + proto_counts + class_counts + proto_prior to {args.out_file}')


if __name__ == '__main__':
    main()
