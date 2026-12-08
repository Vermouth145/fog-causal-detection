#!/usr/bin/env python3
"""Verify local-code imports, artifact hashes, checkpoint loading and inference."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

import hashlib
import json
import torch
import mmdet
from mmengine.config import Config
from mmengine.runner import Runner, load_checkpoint
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.utils import register_all_modules

torch.set_num_threads(1)
assert ROOT in Path(mmdet.__file__).resolve().parents, mmdet.__file__
register_all_modules(init_default_scope=True)
models = json.loads((ROOT / 'provenance/models.json').read_text())
reports = []
for record in models:
    checkpoint = ROOT / record['checkpoint']
    h = hashlib.sha256()
    with checkpoint.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    assert h.hexdigest() == record['checkpoint_sha256']
    cfg = Config.fromfile(str(ROOT / record['config']))
    assert cfg.model.roi_head.bbox_head.type == 'Shared2FCBBoxHead_Decouple_Interve'
    # Full detector state is loaded below, so skip external pretraining initialization.
    cfg.model.backbone.init_cfg = None
    model = MODELS.build(cfg.model)
    raw = load_checkpoint(model, str(checkpoint), map_location='cpu', strict=True)
    actual = model.state_dict()
    expected = raw['state_dict']
    assert set(actual) == set(expected)
    unequal = [key for key in actual if not torch.equal(actual[key].cpu(), expected[key])]
    assert not unequal, unequal
    assert all(torch.isfinite(v).all() for v in actual.values() if v.is_floating_point())
    model.eval()
    sample = DetDataSample()
    sample.set_metainfo(dict(img_id=0, ori_shape=(128, 128), img_shape=(128, 128),
                             pad_shape=(128, 128), batch_input_shape=(128, 128),
                             scale_factor=(1., 1.)))
    with torch.no_grad():
        predictions = model.predict(torch.zeros(1, 3, 128, 128), [sample], rescale=False)
    assert len(predictions) == 1
    pred = predictions[0].pred_instances
    assert torch.isfinite(pred.bboxes).all() and torch.isfinite(pred.scores).all()
    loader = Runner.build_dataloader(cfg.test_dataloader)
    batch = next(iter(loader))
    assert len(batch['data_samples']) == 1
    report = dict(name=record['name'], imported_mmdet=str(Path(mmdet.__file__).resolve()),
                  checkpoint_sha256=h.hexdigest(), exact_state_tensors=len(actual),
                  strict_load_passed=True, all_tensors_finite=True,
                  synthetic_inference_passed=True, synthetic_detection_count=len(pred),
                  real_test_pipeline_passed=True,
                  first_test_image=batch['data_samples'][0].img_path,
                  test_dataset_size=len(loader.dataset))
    reports.append(report)
    print('MODEL_VERIFIED', json.dumps(report), flush=True)
    del loader, batch, model, actual, expected, raw

(ROOT / 'provenance/verification.json').write_text(json.dumps(reports, indent=2))
print('ALL_PROJECT_CHECKS_PASSED', ROOT, flush=True)
