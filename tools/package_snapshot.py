"""Create a non-destructive, method-only paper project on the research server."""
import ast
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

import torch
from mmengine.config import Config

SOURCE = Path('/data/qinhui/codes/mmdetection')
DEST = Path('/data/qinhui/codes/fog_causal_paper_20261208')
if DEST.exists():
    raise FileExistsError('Refusing to overwrite an existing project: ' + str(DEST))
DEST.mkdir()
for name in ['configs/paper', 'checkpoints', 'dictionaries', 'provenance/checkpoint_configs',
             'provenance/current_configs', 'docs', 'tools/analysis_tools', 'tools/dictionary',
             'tools/pseudo_masks', 'tools/misc/hazy_utils']:
    (DEST / name).mkdir(parents=True, exist_ok=True)

copied = []
adaptations = []


def digest(path):
    h = hashlib.sha256()
    with open(str(path), 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def copy_file(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))
    hs, hd = digest(src), digest(dst)
    assert hs == hd, str(dst)
    copied.append(dict(source=str(src), destination=str(dst.relative_to(DEST)),
                       size_bytes=dst.stat().st_size, source_sha256=hs, copied_sha256=hd))


def copy_tree(src, dst):
    for p in sorted(src.rglob('*')):
        if '__pycache__' in p.parts or p.suffix in ['.pyc', '.pyo']:
            continue
        if p.is_file():
            copy_file(p, dst / p.relative_to(src))


# Preserve MMDetection support code so registry imports do not depend on the old checkout.
copy_tree(SOURCE / 'mmdet', DEST / 'mmdet')
copy_tree(SOURCE / 'requirements', DEST / 'requirements')
for name in ['LICENSE', 'setup.py', 'setup.cfg', 'requirements.txt', 'MANIFEST.in']:
    copy_file(SOURCE / name, DEST / name)
copy_file(SOURCE / 'README.md', DEST / 'docs/upstream_README.md')
copy_file(SOURCE / 'tools/misc/hazy_utils/feature_visualization.py',
          DEST / 'tools/misc/hazy_utils/feature_visualization.py')

specs = [
    ('vocfoggy', 'ckpt/voc_hazy/seed42/random1/intervention/faster-rcnn-r50_fpn_1x_Mine_k15_decouple_fg_bceLoss_weight0.5/epoch_12.pth',
     'configs/hazy_detection/intervention/faster-rcnn_r50_fpn_1x_Mine_decouple_k15_fg_bceLoss_weight0.5.py'),
    ('foc', 'ckpt/foc3/intervention/faster-r50_fpn_Mine_decouple_k15_fg_bceLoss_weight1/epoch_8.pth',
     'configs/hazy_detection/intervention/faster-rcnn_r50_fpn_fog3_cityscapes_Mine_decouple_k15_fg_bceLoss_weight1.py'),
    ('rtts', 'ckpt/RTTS_split4/faster-rcnn_r50_fpn_1x_Mine_decouple_k15_fg_bceLoss_weight0.5/epoch_12.pth',
     'configs/hazy_detection/intervention/faster-rcnn_r50_fpn_1x_Mine_decouple_k15_fg_bceLoss_weight0.5_RTTS.py'),
]
models = []
for name, checkpoint_rel, current_config_rel in specs:
    checkpoint = SOURCE / checkpoint_rel
    raw = torch.load(str(checkpoint), map_location='cpu')
    meta = raw['meta']
    original_cfg = meta['cfg']
    (DEST / 'provenance/checkpoint_configs' / (name + '.py')).write_text(original_cfg)
    cfg = Config.fromstring(original_cfg, file_format='.py')
    head = cfg.model.roi_head.bbox_head
    assert head.type == 'Shared2FCBBoxHead_Decouple_Interve'
    dictionary = Path(head.confounder_path)
    copy_file(checkpoint, DEST / 'checkpoints' / (name + '.pth'))
    copy_file(dictionary, DEST / 'dictionaries' / (name + '.pth'))
    copy_file(SOURCE / current_config_rel, DEST / 'provenance/current_configs' / (name + '.py'))
    rawdict = torch.load(str(dictionary), map_location='cpu')
    state = raw['state_dict']
    proto = torch.stack([rawdict['prototypes'][i] for i in range(head.num_classes)])
    checkpoint_proto = state['roi_head.bbox_head.confounder_dict']
    same_proto = torch.equal(proto, checkpoint_proto)
    dictionary_summary = dict(source=str(dictionary), matches_checkpoint_prototypes=same_proto,
                              shape=list(checkpoint_proto.shape))
    assert same_proto, 'Dictionary prototypes changed since training: ' + name
    cfg.model.roi_head.bbox_head.confounder_path = 'dictionaries/' + name + '.pth'
    cfg.work_dir = 'work_dirs/' + name
    cfg.resume = False
    cfg.dump(str(DEST / 'configs/paper' / (name + '.py')))
    curr = Config.fromfile(str(SOURCE / current_config_rel))
    models.append(dict(name=name, source_checkpoint=str(checkpoint),
                       checkpoint='checkpoints/' + name + '.pth',
                       checkpoint_sha256=digest(checkpoint), epoch=meta['epoch'],
                       config='configs/paper/' + name + '.py',
                       detector=cfg.model.type, backbone=cfg.model.backbone.type,
                       bbox_head=head.type, num_classes=head.num_classes,
                       classes=list(meta.get('dataset_meta', {}).get('classes', [])),
                       learning_rate=cfg.optim_wrapper.optimizer.lr,
                       foreground_loss_weight=cfg.model.backbone.bce_loss_weight,
                       dictionary=dictionary_summary,
                       current_source_head=curr.model.roi_head.bbox_head.type,
                       config_source='checkpoint meta.cfg'))
    adaptations.append(name + ': export a fully resolved config from checkpoint meta.cfg; change only dictionary path, work_dir and resume=False')
    print('COPIED_MODEL', name, 'dictionary matches checkpoint', same_proto, flush=True)

for folder, names in [
    ('tools', ['train.py', 'test.py']),
    ('tools/analysis_tools', ['extract_fog_features.py', 'tsne_fog_analysis.py', 'tsne_fog_pooled.py']),
]:
    for name in names:
        copy_file(SOURCE / folder / name, DEST / folder / name)

dictionary_tools = ['dic_extract_EMA_with_prior.py', 'dic_extract_EMA_with_prior_voc.py',
                    'dic_extract_EMA_with_prior_rtts.py', 'merge_fog_level_dict_with_prior.py',
                    'merge_prototypes_with_empirical_prior.py', 'validate_fog_dictionary.py']
for name in dictionary_tools:
    copy_file(SOURCE / 'tools/misc/Intervention' / name, DEST / 'tools/dictionary' / name)
for name in ['seg_voc_by_boxes.py', 'seg_voc_by_boxes_merge.py']:
    copy_file(Path('/data_HDD16TB/qinhui/codes/sam2/tools') / name, DEST / 'tools/pseudo_masks' / name)

# Use the new checkout even when mmdet is editable-installed from the old checkout.
for relative in ['tools/train.py', 'tools/test.py', 'tools/analysis_tools/extract_fog_features.py'] + [
        'tools/dictionary/' + name for name in dictionary_tools]:
    p = DEST / relative
    txt = p.read_text()
    tree = ast.parse(txt)
    prefix_nodes = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == '__future__']
    insert_line = max([n.end_lineno for n in prefix_nodes] + [
        tree.body[0].end_lineno if isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Str) else 0,
        2 if txt.startswith('#!') and 'coding' in '\n'.join(txt.splitlines()[:2]) else 1 if txt.startswith('#!') else 0])
    parent_count = len(Path(relative).parts) - 1
    block = '\nimport os as _paper_os\nimport sys as _paper_sys\nfrom pathlib import Path as _PaperPath\n_paper_root = _PaperPath(__file__).resolve().parents[{}]\n_paper_sys.path.insert(0, str(_paper_root))\n_paper_os.chdir(str(_paper_root))\n'.format(parent_count - 1)
    # tools/train.py -> parents[1]; tools/dictionary/x.py -> parents[2].
    block = block.replace('parents[{}]'.format(parent_count - 1), 'parents[{}]'.format(parent_count))
    lines = txt.splitlines(keepends=True)
    lines.insert(insert_line, block + '\n')
    txt = ''.join(lines)
    if relative == 'tools/train.py':
        txt = txt.replace('os.environ["CUDA_VISIBLE_DEVICES"] = "3"', '# GPU selection is controlled by the caller via CUDA_VISIBLE_DEVICES.')
        txt = txt.replace('os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"', 'os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")')
    p.write_text(txt)
    compile(txt, str(p), 'exec')
    adaptations.append(relative + ': bootstrap imports and working directory to the new project; train.py no longer forces GPU 3')

# Store environment evidence without changing or installing anything in the shared environment.
env = subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True)
(DEST / 'provenance/environment.freeze.txt').write_text(env)
try:
    import mmcv, mmengine, mmdet, torchvision, sklearn, transformers
    versions = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    torchvision=torchvision.__version__, mmcv=mmcv.__version__, mmengine=mmengine.__version__,
                    mmdet=mmdet.__version__, sklearn=sklearn.__version__, transformers=transformers.__version__)
except Exception as exc:
    versions = {'version_capture_error': repr(exc)}
(DEST / 'provenance/environment.json').write_text(json.dumps(versions, indent=2))
core_files = {
    'FPB and ResNet_FG': 'mmdet/models/backbones/resnet_fg.py',
    'FPB loss integration': 'mmdet/models/detectors/faster_rcnn_fg.py',
    'CIM and gated semantic fusion': 'mmdet/models/roi_heads/bbox_heads/convfc_bbox_head_interve.py',
    'Mask datasets (VOCfoggy, RTTS)': 'mmdet/datasets/coco_mask.py',
    'Mask dataset (FOC)': 'mmdet/datasets/cityscapes.py',
    'Mask loading': 'mmdet/datasets/transforms/loading.py',
    'Mask resize and flip': 'mmdet/datasets/transforms/transforms.py',
    'Mask packing': 'mmdet/datasets/transforms/formatting.py',
    'Mask-aware data preprocessing': 'mmdet/models/data_preprocessors/data_preprocessor.py',
}
(DEST / 'provenance/core_code_map.json').write_text(json.dumps(core_files, indent=2))
(DEST / 'provenance/models.json').write_text(json.dumps(models, indent=2))
(DEST / 'provenance/copy_manifest.json').write_text(json.dumps(copied, indent=2))
(DEST / 'provenance/adaptations.json').write_text(json.dumps(adaptations, indent=2))
copy_file(Path(__file__), DEST / 'tools/package_snapshot.py')
print('PROJECT_CREATED', DEST, 'FILES_COPIED', len(copied), flush=True)
