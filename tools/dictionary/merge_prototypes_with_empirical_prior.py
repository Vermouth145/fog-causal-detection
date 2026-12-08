#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_prototypes_with_prior.py

合并多雾度词典并按雾度权重合并 proto_prior。

Usage:
    python merge_prototypes_with_prior.py \
        --paths fog1.pth fog2.pth fog3.pth \
        --out merged_45.pth \
        --k 15 \
        --pad repeat \
        --mode union \
        --l2norm \
        --fog-weights auto
"""

import os as _paper_os
import sys as _paper_sys
from pathlib import Path as _PaperPath
_paper_root = _PaperPath(__file__).resolve().parents[2]
_paper_sys.path.insert(0, str(_paper_root))
_paper_os.chdir(str(_paper_root))

import argparse
import torch
import math
from collections import defaultdict

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--paths', nargs=3, required=True, help='三个 pth 文件路径（按雾度顺序）')
    p.add_argument('--out', required=True, help='输出文件路径，例如 merged_45.pth')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--pad', choices=('repeat','mean','zero'), default='repeat')
    p.add_argument('--mode', choices=('union','intersection'), default='union')
    p.add_argument('--l2norm', action='store_true')
    p.add_argument('--fog-weights', nargs='*', default=['auto'],
                   help="'auto' (按每份 pth 的 total_rois 权重) 或 三个浮点数，如 0.2 0.5 0.3")
    p.add_argument('--prior-temperature', type=float, default=1.0,
                   help='用于对最终合并 prior 的温度缩放，<1 放大差异')
    p.add_argument('--eps', type=float, default=1e-6, help='平滑常数')
    return p.parse_args()

def load_pth_struct(path):
    data = torch.load(path, map_location='cpu')
    # Expected keys (best): prototypes, proto_counts, class_counts, proto_prior(optional)
    protos = data.get('prototypes', None)
    counts = data.get('proto_counts', None)
    class_counts = data.get('class_counts', None)
    proto_prior = data.get('proto_prior', None)
    # also accept legacy where file is dict[class]->Tensor[K,D]
    if protos is None:
        # try fallback: treat entire file as prototypes dict
        protos = {}
        for k, v in data.items():
            try:
                cls = int(k)
            except Exception:
                continue
            if torch.is_tensor(v):
                protos[cls] = v
            else:
                protos[cls] = torch.tensor(v, dtype=torch.float32)
    return protos, counts, class_counts, proto_prior, data

def pad_prototypes(mat, target_k, method='repeat'):
    # mat: Tensor [k_exist, D] (can be zeros placeholder)
    if mat is None or mat.numel() == 0:
        # assume caller gave zeros placeholder with shape (0,D) — cannot infer D here
        raise ValueError('pad_prototypes: mat is None or empty; caller must handle constructing placeholder with known D')
    k_exist, D = mat.shape
    if k_exist == target_k:
        return mat.clone()
    if k_exist == 0:
        return torch.zeros((target_k, D), dtype=mat.dtype)
    if method == 'repeat':
        repeats = math.ceil(target_k / k_exist)
        tiled = mat.repeat(repeats, 1)
        return tiled[:target_k].clone()
    elif method == 'mean':
        mean_vec = mat.mean(dim=0, keepdim=True)
        return mean_vec.repeat(target_k, 1).clone()
    elif method == 'zero':
        return torch.zeros((target_k, D), dtype=mat.dtype)
    else:
        raise ValueError(f'Unknown pad method: {method}')

def l2_row_normalize(t):
    norms = t.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
    return t / norms

def main():
    args = parse_args()
    paths = args.paths
    K = args.k
    pad_method = args.pad
    mode = args.mode
    do_l2 = args.l2norm
    eps = args.eps

    print('Loading pth files...')
    all_data = []
    total_rois_per_file = []
    for p in paths:
        protos, proto_counts, class_counts, proto_prior, raw = load_pth_struct(p)
        if protos is None:
            raise RuntimeError(f'{p} missing prototypes key and fallback failed')
        # compute total rois for automatic fog weight if class_counts provided
        if class_counts is not None:
            total = sum([int(v) for v in class_counts.values()])
        else:
            # fallback: sum of proto_counts if available
            if proto_counts is not None:
                total = 0
                for v in proto_counts.values():
                    total += v.sum().item()
            else:
                # fallback: estimate from number of prototypes * K (not ideal)
                total = len(protos) * K
        total_rois_per_file.append(float(total))
        all_data.append(dict(
            path=p,
            protos=protos,
            proto_counts=proto_counts,
            class_counts=class_counts,
            proto_prior=proto_prior,
            total_rois=total,
            raw=raw
        ))
        print(f'  {p}: total_rois={total}, classes={len(protos)}')

    # determine classes set
    sets = [set(d['protos'].keys()) for d in all_data]
    if mode == 'union':
        classes = set.union(*sets)
    else:
        classes = set.intersection(*sets)
    classes = sorted(classes)
    if not classes:
        raise RuntimeError('No classes to merge')

    # infer num_classes as max class id + 1 (to align flat proto_prior slicing)
    num_classes = max(classes) + 1

    # determine D (feature dim) by first available class/proto
    D = None
    for d in all_data:
        for v in d['protos'].values():
            D = v.shape[1]
            break
        if D is not None:
            break
    if D is None:
        raise RuntimeError('Cannot determine prototype feature dim D')

    # parse fog-weights
    if len(args.fog_weights) == 1 and args.fog_weights[0] == 'auto':
        s = sum(total_rois_per_file)
        fog_weights = [x / s for x in total_rois_per_file]
    else:
        if len(args.fog_weights) != len(paths):
            raise RuntimeError('fog-weights must be "auto" or provide same number of floats as paths')
        fog_weights = [float(x) for x in args.fog_weights]
        s = sum(fog_weights)
        fog_weights = [x / s for x in fog_weights]

    print('fog weights:', fog_weights)

    merged_protos = {}
    merged_counts = {}
    merged_per_class_prior = {}  # per-class proto prior (length F*K)

    F = len(paths)  # number of fog files

    for cls in classes:
        parts = []
        counts_parts = []
        per_fog_priors = []  # each element is Tensor[K] for this class, in fog order

        for idx, d in enumerate(all_data):
            protos_dict = d['protos']
            counts_dict = d['proto_counts']
            class_counts_dict = d['class_counts']
            proto_prior_file = d['proto_prior']
            total_rois_file = float(d['total_rois'])

            # load prototypes for this class (may be missing)
            if cls in protos_dict:
                mat = protos_dict[cls]
                if not torch.is_tensor(mat):
                    mat = torch.tensor(mat, dtype=torch.float32)
                mat = mat.clone().to(dtype=torch.float32)
                k_exist = mat.shape[0]
            else:
                # create 0xD placeholder; pad_prototypes requires known D, so create (0,D) by using zeros then handle
                mat = torch.zeros((0, D), dtype=torch.float32)
                k_exist = 0

            # pad/truncate prototypes to target K
            if k_exist == 0:
                # build a zero 1xD to let pad_prototypes handle method 'repeat' gracefully
                padded = pad_prototypes(torch.zeros((1, D), dtype=torch.float32), K, method=pad_method)
            elif k_exist < K:
                padded = pad_prototypes(mat, K, method=pad_method)
            elif k_exist > K:
                padded = mat[:K].clone()
            else:
                padded = mat.clone()

            parts.append(padded)
            # counts
            if counts_dict is not None and cls in counts_dict:
                c_counts = counts_dict[cls].clone().to(dtype=torch.float32)
                # pad/truncate counts to K
                if c_counts.numel() < K:
                    pad = torch.zeros((K - c_counts.numel(),), dtype=c_counts.dtype)
                    c_counts = torch.cat([c_counts, pad], dim=0)
                else:
                    c_counts = c_counts[:K]
            else:
                c_counts = torch.zeros((K,), dtype=torch.float32)
            counts_parts.append(c_counts)

            # ---------- compute per-fog per-class prior P_f(Z_{c,k}) ----------
            # Priority: use proto_prior saved in file if available (supports flat tensor or dict per-class)
            if proto_prior_file is not None:
                # if tensor (flat)
                if torch.is_tensor(proto_prior_file):
                    pp_flat = proto_prior_file.float().view(-1)
                    # infer K_file (may differ)
                    if pp_flat.numel() % num_classes != 0:
                        # can't evenly slice -> fallback to counts
                        use_file_prior = False
                    else:
                        K_file = pp_flat.numel() // num_classes
                        start = cls * K_file
                        end = (cls + 1) * K_file
                        slice_c = pp_flat[start:end]  # length K_file
                        if slice_c.numel() == 0:
                            inside_prior = torch.full((K,), 1.0 / float(K), dtype=torch.float32)
                        else:
                            # pad/truncate to K
                            if slice_c.numel() < K:
                                repeats = int(math.ceil(K / float(slice_c.numel()))) if slice_c.numel() > 0 else 1
                                slice_pad = slice_c.repeat(repeats)[:K]
                            else:
                                slice_pad = slice_c[:K]
                            # renormalize inside-class
                            if slice_pad.sum() > 0:
                                inside_prior = (slice_pad + eps) / (slice_pad.sum() + eps * K)
                            else:
                                inside_prior = torch.full((K,), 1.0 / float(K), dtype=torch.float32)
                        use_file_prior = True
                elif isinstance(proto_prior_file, dict):
                    if cls in proto_prior_file:
                        pp_c = torch.tensor(proto_prior_file[cls], dtype=torch.float32).view(-1)
                        if pp_c.numel() < K:
                            repeats = int(math.ceil(K / float(pp_c.numel()))) if pp_c.numel() > 0 else 1
                            slice_pad = pp_c.repeat(repeats)[:K]
                        else:
                            slice_pad = pp_c[:K]
                        if slice_pad.sum() > 0:
                            inside_prior = (slice_pad + eps) / (slice_pad.sum() + eps * K)
                        else:
                            inside_prior = torch.full((K,), 1.0 / float(K), dtype=torch.float32)
                        use_file_prior = True
                    else:
                        use_file_prior = False
                else:
                    use_file_prior = False
            else:
                use_file_prior = False

            if not use_file_prior:
                # compute from counts if available
                sum_c = c_counts.sum().item()
                if sum_c <= 0:
                    inside_prior = torch.full((K,), 1.0 / float(K), dtype=torch.float32)
                else:
                    inside_prior = (c_counts + eps) / (sum_c + eps * K)

            # compute class prior in this fog file
            if class_counts_dict is not None and cls in class_counts_dict:
                cls_cnt = float(class_counts_dict.get(cls, 0))
                class_prior = cls_cnt / (total_rois_file + eps) if total_rois_file > 0 else 1.0 / float(num_classes)
            else:
                # fallback: use relative counts (sum of c_counts) / total_rois_file
                cls_cnt_est = c_counts.sum().item()
                class_prior = (cls_cnt_est / (total_rois_file + eps)) if total_rois_file > 0 else 1.0 / float(num_classes)

            proto_prior_f_c = inside_prior * class_prior  # [K]
            # numeric safety: normalize inside class so per-class mass is class_prior
            if proto_prior_f_c.sum() > 0:
                proto_prior_f_c = proto_prior_f_c / (proto_prior_f_c.sum() + eps)
                # multiply to ensure the class-level marginal equals class_prior (approx)
                proto_prior_f_c = proto_prior_f_c * class_prior
            else:
                proto_prior_f_c = torch.full((K,), 1.0 / float(K), dtype=torch.float32) * class_prior

            per_fog_priors.append(proto_prior_f_c)

        # concat parts (F*K, D)
        concat = torch.cat(parts, dim=0)
        concat_counts = torch.cat(counts_parts, dim=0)

        if do_l2:
            concat = l2_row_normalize(concat)

        merged_protos[cls] = concat  # [F*K, D]
        merged_counts[cls] = concat_counts  # [F*K]

        # build per-class merged prior: weight per-fog by fog_weights and flatten order must match concat
        per_fog_priors_tensor = torch.stack(per_fog_priors, dim=0)  # [F, K]
        per_fog_priors_flat = per_fog_priors_tensor.view(-1)  # [F*K]
        # construct weights per-fog repeated K
        w = torch.tensor(fog_weights, dtype=torch.float32).unsqueeze(1).repeat(1, K).view(-1)
        proto_prior_c = per_fog_priors_flat * w  # weighted sum (unnormalized)
        # IMPORTANT: DO NOT normalize the entire per-class vector to sum to 1.
        # Its total mass must remain sum_f w_f * P_f(T=cls), preserving empirical
        # class frequencies instead of forcing a uniform 1/num_classes prior.
        # If temperature is used, soften only the conditional distribution over
        # K prototypes within each (fog, class) group, preserving group mass.
        if args.prior_temperature != 1.0:
            fog_class_prior = per_fog_priors_tensor * torch.tensor(
                fog_weights, dtype=torch.float32).view(F, 1)
            mass_by_fog = fog_class_prior.sum(dim=1, keepdim=True)  # [F, 1]
            conditional = torch.softmax(
                torch.log(fog_class_prior.clamp_min(eps)) / args.prior_temperature,
                dim=1,
            )
            proto_prior_c = (conditional * mass_by_fog).reshape(-1)

        merged_per_class_prior[cls] = proto_prior_c  # [F*K], unnormalized per class

    # flatten across classes in class order
    proto_prior_list = []
    for cls in classes:
        proto_prior_list.append(merged_per_class_prior[cls])
    proto_prior_flat = torch.cat(proto_prior_list, dim=0)  # [C * F * K]

    # final global normalize (sum = 1)
    if proto_prior_flat.sum() > 0:
        proto_prior_flat = proto_prior_flat / proto_prior_flat.sum()
    else:
        proto_prior_flat = torch.full_like(proto_prior_flat, 1.0 / float(proto_prior_flat.numel()))

    # sanity checks
    expected_len = len(classes) * F * K
    assert proto_prior_flat.numel() == expected_len, f'proto_prior length {proto_prior_flat.numel()} != expected {expected_len}'
    for cls in classes:
        assert merged_protos[cls].shape[0] == F * K, f'class {cls} protos len {merged_protos[cls].shape[0]} != {F*K}'

    # Save merged dict
    save_dict = dict(
        prototypes=merged_protos,
        proto_counts=merged_counts,
        proto_prior=proto_prior_flat,
        meta=dict(
            num_prototypes_per_fog=K,
            fog_paths=paths,
            fog_weights=fog_weights,
            prior_mode='empirical_class_frequency',
            prior_temperature=args.prior_temperature
        )
    )
    torch.save(save_dict, args.out)
    print(f'[Done] saved merged dict to {args.out} with classes={len(merged_protos)}')

if __name__ == '__main__':
    main()
