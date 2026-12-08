#!/usr/bin/env python3

import os as _paper_os
import sys as _paper_sys
from pathlib import Path as _PaperPath
_paper_root = _PaperPath(__file__).resolve().parents[2]
_paper_sys.path.insert(0, str(_paper_root))
_paper_os.chdir(str(_paper_root))

import argparse
import json
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dictionary')
    parser.add_argument('--num-classes', type=int, default=5)
    parser.add_argument('--prototypes-per-class', type=int, default=45)
    parser.add_argument('--feature-dim', type=int, default=1024)
    args = parser.parse_args()
    data = torch.load(args.dictionary, map_location='cpu')
    report = {'path': args.dictionary, 'keys': list(data), 'classes': {}}
    assert sorted(data['prototypes']) == list(range(args.num_classes))
    for class_id in range(args.num_classes):
        proto = data['prototypes'][class_id]
        counts = data['proto_counts'][class_id]
        assert tuple(proto.shape) == (args.prototypes_per_class, args.feature_dim)
        assert tuple(counts.shape) == (args.prototypes_per_class,)
        assert torch.isfinite(proto).all() and torch.isfinite(counts).all()
        assert torch.all(counts >= 0)
        report['classes'][class_id] = {
            'prototype_shape': list(proto.shape),
            'count_shape': list(counts.shape),
            'count_sum': float(counts.sum()),
        }
    prior = data['proto_prior'].float().view(-1)
    assert prior.numel() == args.num_classes * args.prototypes_per_class
    assert torch.isfinite(prior).all() and torch.all(prior >= 0)
    assert torch.isclose(prior.sum(), torch.tensor(1.0), atol=1e-6)
    per_class_mass = prior.view(args.num_classes, args.prototypes_per_class).sum(1)
    assert torch.allclose(per_class_mass,
                          torch.full_like(per_class_mass, 1.0 / args.num_classes),
                          atol=1e-6)
    report['prior'] = {
        'length': prior.numel(), 'sum': float(prior.sum()),
        'min': float(prior.min()), 'max': float(prior.max()),
        'class_mass': per_class_mass.tolist(),
    }
    report['meta'] = data.get('meta', {})
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
