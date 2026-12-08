# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os.path as osp
import os
import logging
from typing import List, Union

import pickle
import gc
import numpy as np

from mmengine.fileio import get_local_path
from mmengine.fileio import join_path, list_from_file, load
from mmengine.logging import print_log

from mmdet.registry import DATASETS
from .api_wrappers import COCO
from .base_det_dataset import BaseDetDataset
from .coco import CocoDataset
from mmengine.dataset import Compose, force_full_init

from typing import Any, Callable, List, Optional, Sequence, Tuple, Union


@DATASETS.register_module()
class RTTSClearHazyDataset(CocoDataset):
    """Dataset for COCO."""

    # METAINFO = {
    #     'classes':
    #     ('person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    #      'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    #      'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
    #      'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    #      'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    #      'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    #      'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
    #      'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    #      'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    #      'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
    #      'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    #      'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    #      'scissors', 'teddy bear', 'hair drier', 'toothbrush'),
    #     # palette is a list of color tuples, which is used for visualization.
    #     'palette':
    #     [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
    #      (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30),
    #      (100, 170, 30), (220, 220, 0), (175, 116, 175), (250, 0, 30),
    #      (165, 42, 42), (255, 77, 255), (0, 226, 252), (182, 182, 255),
    #      (0, 82, 0), (120, 166, 157), (110, 76, 0), (174, 57, 255),
    #      (199, 100, 0), (72, 0, 118), (255, 179, 240), (0, 125, 92),
    #      (209, 0, 151), (188, 208, 182), (0, 220, 176), (255, 99, 164),
    #      (92, 0, 73), (133, 129, 255), (78, 180, 255), (0, 228, 0),
    #      (174, 255, 243), (45, 89, 255), (134, 134, 103), (145, 148, 174),
    #      (255, 208, 186), (197, 226, 255), (171, 134, 1), (109, 63, 54),
    #      (207, 138, 255), (151, 0, 95), (9, 80, 61), (84, 105, 51),
    #      (74, 65, 105), (166, 196, 102), (208, 195, 210), (255, 109, 65),
    #      (0, 143, 149), (179, 0, 194), (209, 99, 106), (5, 121, 0),
    #      (227, 255, 205), (147, 186, 208), (153, 69, 1), (3, 95, 161),
    #      (163, 255, 0), (119, 0, 170), (0, 182, 199), (0, 165, 120),
    #      (183, 130, 88), (95, 32, 0), (130, 114, 135), (110, 129, 133),
    #      (166, 74, 118), (219, 142, 185), (79, 210, 114), (178, 90, 62),
    #      (65, 70, 15), (127, 167, 115), (59, 105, 106), (142, 108, 45),
    #      (196, 172, 0), (95, 54, 80), (128, 76, 255), (201, 57, 1),
    #      (246, 0, 122), (191, 162, 208)]
    # }

    # METAINFO = {
    #     'classes':
    #     ('Cone dummy mine', 'Linear target', 'Tyre', 'Sphere mine', 'rock', 'trapezoid', 'concrete cube',
    #      'Cylinder mine', 'area target', 'Cylinder drum'),
    #     # ('ball', 'circle cage', 'cube', 'cylinder', 'human body', 'metal bucket', 'plane',
    #     #  'rov', 'square cage', 'tyre'),
    #     # palette is a list of color tuples, which is used for visualization.
    #     'palette':
    #     [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
    #      (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30)]
    # }

    METAINFO = {
        'classes':
        ('bicycle', 'bus', 'car', 'motorbike', 'person'),
        # palette is a list of color tuples, which is used for visualization.
        'palette':
            [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228)]
    }
    COCOAPI = COCO
    # ann_id is unique in coco dataset.
    ANN_ID_UNIQUE = True

    def load_data_list(self) -> list:
        # 调用父类方法加载 COCO 格式的数据列表
        data_list = super().load_data_list()

        # 为每个数据项添加成对图像路径
        for item in data_list:
            filename = osp.basename(item['img_path'])
            # filename_clear = filename.rsplit("_", 1)[0] + '.jpg'
            filename_clear = '/train_DCP/' + filename
            # item['hazy_img_path'] = osp.join(self.data_prefix, filename)
            parent = os.path.dirname(os.path.normpath(self.data_prefix['img']))
            item['clear_img_path'] = os.path.join(parent, filename_clear.lstrip('/'))
            # item['clear_img_path'] = osp.join(self.data_prefix['img'].split('/')[0], filename_clear)

        return data_list

    def get_data_info(self, idx: int) -> dict:
        # 调用父类方法获取数据信息
        data_info = super().get_data_info(idx)

        # 添加有雾和清晰图像的路径
        # data_info['hazy_img_path'] = self.data_list[idx]['hazy_img_path']
        data_info['clear_img_path'] = self.data_list[idx]['clear_img_path']
        return data_info

    def _serialize_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Serialize ``self.data_list`` to save memory when launching multiple
        workers in data loading. This function will be called in ``full_init``.

        Hold memory using serialized objects, and data loader workers can use
        shared RAM from master process instead of making a copy.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Serialized result and corresponding
            address.
        """

        def _serialize(data):
            buffer = pickle.dumps(data, protocol=4)
            return np.frombuffer(buffer, dtype=np.uint8)

        # Serialize data information list avoid making multiple copies of
        # `self.data_list` when iterate `import torch.utils.data.dataloader`
        # with multiple workers.
        data_list = [_serialize(x) for x in self.data_list]
        address_list = np.asarray([len(x) for x in data_list], dtype=np.int64)
        data_address: np.ndarray = np.cumsum(address_list)
        # TODO Check if np.concatenate is necessary
        data_bytes = np.concatenate(data_list)
        # Empty cache for preventing making multiple copies of
        # `self.data_info` when loading data multi-processes.
        # self.data_list.clear()
        gc.collect()
        return data_bytes, data_address

@DATASETS.register_module()
class CocoClearHazyDataset(CocoDataset):
    """Dataset for COCO."""

    # METAINFO = {
    #     'classes':
    #     ('person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    #      'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    #      'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
    #      'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    #      'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    #      'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    #      'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
    #      'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    #      'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    #      'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
    #      'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    #      'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    #      'scissors', 'teddy bear', 'hair drier', 'toothbrush'),
    #     # palette is a list of color tuples, which is used for visualization.
    #     'palette':
    #     [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
    #      (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30),
    #      (100, 170, 30), (220, 220, 0), (175, 116, 175), (250, 0, 30),
    #      (165, 42, 42), (255, 77, 255), (0, 226, 252), (182, 182, 255),
    #      (0, 82, 0), (120, 166, 157), (110, 76, 0), (174, 57, 255),
    #      (199, 100, 0), (72, 0, 118), (255, 179, 240), (0, 125, 92),
    #      (209, 0, 151), (188, 208, 182), (0, 220, 176), (255, 99, 164),
    #      (92, 0, 73), (133, 129, 255), (78, 180, 255), (0, 228, 0),
    #      (174, 255, 243), (45, 89, 255), (134, 134, 103), (145, 148, 174),
    #      (255, 208, 186), (197, 226, 255), (171, 134, 1), (109, 63, 54),
    #      (207, 138, 255), (151, 0, 95), (9, 80, 61), (84, 105, 51),
    #      (74, 65, 105), (166, 196, 102), (208, 195, 210), (255, 109, 65),
    #      (0, 143, 149), (179, 0, 194), (209, 99, 106), (5, 121, 0),
    #      (227, 255, 205), (147, 186, 208), (153, 69, 1), (3, 95, 161),
    #      (163, 255, 0), (119, 0, 170), (0, 182, 199), (0, 165, 120),
    #      (183, 130, 88), (95, 32, 0), (130, 114, 135), (110, 129, 133),
    #      (166, 74, 118), (219, 142, 185), (79, 210, 114), (178, 90, 62),
    #      (65, 70, 15), (127, 167, 115), (59, 105, 106), (142, 108, 45),
    #      (196, 172, 0), (95, 54, 80), (128, 76, 255), (201, 57, 1),
    #      (246, 0, 122), (191, 162, 208)]
    # }

    # METAINFO = {
    #     'classes':
    #     ('Cone dummy mine', 'Linear target', 'Tyre', 'Sphere mine', 'rock', 'trapezoid', 'concrete cube',
    #      'Cylinder mine', 'area target', 'Cylinder drum'),
    #     # ('ball', 'circle cage', 'cube', 'cylinder', 'human body', 'metal bucket', 'plane',
    #     #  'rov', 'square cage', 'tyre'),
    #     # palette is a list of color tuples, which is used for visualization.
    #     'palette':
    #     [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
    #      (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30)]
    # }

    METAINFO = {
        'classes':
        ('bicycle', 'bus', 'car', 'motorbike', 'person'),
        # palette is a list of color tuples, which is used for visualization.
        'palette':
            [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228)]
    }
    COCOAPI = COCO
    # ann_id is unique in coco dataset.
    ANN_ID_UNIQUE = True

    def load_data_list(self) -> list:
        # 调用父类方法加载 COCO 格式的数据列表
        data_list = super().load_data_list()

        # 为每个数据项添加成对图像路径
        for item in data_list:
            filename = osp.basename(item['img_path'])
            # filename_clear = filename.rsplit("_", 1)[0] + '.jpg'
            filename_clear = filename.split("_0.")[0] + '.jpg'
            # item['hazy_img_path'] = osp.join(self.data_prefix, filename)
            item['clear_img_path'] = osp.join(self.data_prefix['img'], filename_clear)

        return data_list

    def get_data_info(self, idx: int) -> dict:
        # 调用父类方法获取数据信息
        data_info = super().get_data_info(idx)

        # 添加有雾和清晰图像的路径
        # data_info['hazy_img_path'] = self.data_list[idx]['hazy_img_path']
        data_info['clear_img_path'] = self.data_list[idx]['clear_img_path']
        return data_info

    def _serialize_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Serialize ``self.data_list`` to save memory when launching multiple
        workers in data loading. This function will be called in ``full_init``.

        Hold memory using serialized objects, and data loader workers can use
        shared RAM from master process instead of making a copy.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Serialized result and corresponding
            address.
        """

        def _serialize(data):
            buffer = pickle.dumps(data, protocol=4)
            return np.frombuffer(buffer, dtype=np.uint8)

        # Serialize data information list avoid making multiple copies of
        # `self.data_list` when iterate `import torch.utils.data.dataloader`
        # with multiple workers.
        data_list = [_serialize(x) for x in self.data_list]
        address_list = np.asarray([len(x) for x in data_list], dtype=np.int64)
        data_address: np.ndarray = np.cumsum(address_list)
        # TODO Check if np.concatenate is necessary
        data_bytes = np.concatenate(data_list)
        # Empty cache for preventing making multiple copies of
        # `self.data_info` when loading data multi-processes.
        # self.data_list.clear()
        gc.collect()
        return data_bytes, data_address

    # def load_data_list(self) -> List[dict]:
    #     """Load annotations from an annotation file named as ``self.ann_file``
    #
    #     Returns:
    #         List[dict]: A list of annotation.
    #     """  # noqa: E501
    #     with get_local_path(
    #             self.ann_file, backend_args=self.backend_args) as local_path:
    #         self.coco = self.COCOAPI(local_path)
    #     # The order of returned `cat_ids` will not
    #     # change with the order of the `classes`
    #     self.cat_ids = self.coco.get_cat_ids(
    #         cat_names=self.metainfo['classes'])
    #     self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
    #     self.cat_img_map = copy.deepcopy(self.coco.cat_img_map)
    #
    #     img_ids = self.coco.get_img_ids()
    #     data_list = []
    #     total_ann_ids = []
    #     for img_id in img_ids:
    #         raw_img_info = self.coco.load_imgs([img_id])[0]
    #         raw_img_info['img_id'] = img_id
    #
    #         ann_ids = self.coco.get_ann_ids(img_ids=[img_id])
    #         raw_ann_info = self.coco.load_anns(ann_ids)
    #         total_ann_ids.extend(ann_ids)
    #
    #         parsed_data_info = self.parse_data_info({
    #             'raw_ann_info':
    #             raw_ann_info,
    #             'raw_img_info':
    #             raw_img_info
    #         })
    #         data_list.append(parsed_data_info)
    #     if self.ANN_ID_UNIQUE:
    #         assert len(set(total_ann_ids)) == len(
    #             total_ann_ids
    #         ), f"Annotation ids in '{self.ann_file}' are not unique!"
    #
    #     del self.coco
    #
    #     return data_list
    #
    # # def load_clear_data_list(self) -> List[dict]:
    # #     """Load annotations from an annotation file named as ``self.ann_file``
    # #
    # #     Returns:
    # #         List[dict]: A list of annotation.
    # #     """  # noqa: E501
    # #     with get_local_path(
    # #             self.clear_ann_file, backend_args=self.backend_args) as local_path:
    # #         self.coco = self.COCOAPI(local_path)
    # #     # The order of returned `cat_ids` will not
    # #     # change with the order of the `classes`
    # #     self.cat_ids = self.coco.get_cat_ids(
    # #         cat_names=self.metainfo['classes'])
    # #     self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
    # #     self.cat_img_map = copy.deepcopy(self.coco.cat_img_map)
    # #
    # #     img_ids = self.coco.get_img_ids()
    # #     data_list = []
    # #     total_ann_ids = []
    # #     for img_id in img_ids:
    # #         raw_img_info = self.coco.load_imgs([img_id])[0]
    # #         raw_img_info['img_id'] = img_id
    # #
    # #         ann_ids = self.coco.get_ann_ids(img_ids=[img_id])
    # #         raw_ann_info = self.coco.load_anns(ann_ids)
    # #         total_ann_ids.extend(ann_ids)
    # #
    # #         parsed_data_info = self.parse_data_info({
    # #             'raw_ann_info':
    # #             raw_ann_info,
    # #             'raw_img_info':
    # #             raw_img_info
    # #         })
    # #         data_list.append(parsed_data_info)
    # #     if self.ANN_ID_UNIQUE:
    # #         assert len(set(total_ann_ids)) == len(
    # #             total_ann_ids
    # #         ), f"Annotation ids in '{self.ann_file}' are not unique!"
    # #
    # #     del self.coco
    # #
    # #     return data_list
    #
    # # @force_full_init
    # # def get_clear_data_info(self, idx: int) -> dict:
    # #     """Get annotation by index and automatically call ``full_init`` if the
    # #     dataset has not been fully initialized.
    # #
    # #     Args:
    # #         idx (int): The index of data.
    # #
    # #     Returns:
    # #         dict: The idx-th annotation of the dataset.
    # #     """
    # #     if self.serialize_data:
    # #         start_addr = 0 if idx == 0 else self.clear_data_address[idx - 1].item()
    # #         end_addr = self.clear_data_address[idx].item()
    # #         bytes = memoryview(
    # #             self.clear_data_bytes[start_addr:end_addr])  # type: ignore
    # #         data_info = pickle.loads(bytes)  # type: ignore
    # #     else:
    # #         data_info = copy.deepcopy(self.clear_data_list[idx])
    # #     # Some codebase needs `sample_idx` of data information. Here we convert
    # #     # the idx to a positive number and save it in data information.
    # #     if idx >= 0:
    # #         data_info['sample_idx'] = idx
    # #     else:
    # #         data_info['sample_idx'] = len(self) + idx
    # #
    # #     return data_info
    #
    # def parse_data_info(self, raw_data_info: dict) -> Union[dict, List[dict]]:
    #     """Parse raw annotation to target format.
    #
    #     Args:
    #         raw_data_info (dict): Raw data information load from ``ann_file``
    #
    #     Returns:
    #         Union[dict, List[dict]]: Parsed annotation.
    #     """
    #     img_info = raw_data_info['raw_img_info']
    #     ann_info = raw_data_info['raw_ann_info']
    #
    #     data_info = {}
    #
    #     # TODO: need to change data_prefix['img'] to data_prefix['img_path']
    #     img_path = osp.join(self.data_prefix['img'], img_info['file_name'])
    #     if self.data_prefix.get('seg', None):
    #         seg_map_path = osp.join(
    #             self.data_prefix['seg'],
    #             img_info['file_name'].rsplit('.', 1)[0] + self.seg_map_suffix)
    #     else:
    #         seg_map_path = None
    #     data_info['img_path'] = img_path
    #     data_info['img_id'] = img_info['img_id']
    #     data_info['seg_map_path'] = seg_map_path
    #     data_info['height'] = img_info['height']
    #     data_info['width'] = img_info['width']
    #
    #     if self.return_classes:
    #         data_info['text'] = self.metainfo['classes']
    #         data_info['caption_prompt'] = self.caption_prompt
    #         data_info['custom_entities'] = True
    #
    #     instances = []
    #     for i, ann in enumerate(ann_info):
    #         instance = {}
    #
    #         if ann.get('ignore', False):
    #             continue
    #         x1, y1, w, h = ann['bbox']
    #         inter_w = max(0, min(x1 + w, img_info['width']) - max(x1, 0))
    #         inter_h = max(0, min(y1 + h, img_info['height']) - max(y1, 0))
    #         if inter_w * inter_h == 0:
    #             continue
    #         if ann['area'] <= 0 or w < 1 or h < 1:
    #             continue
    #         if ann['category_id'] not in self.cat_ids:
    #             continue
    #         bbox = [x1, y1, x1 + w, y1 + h]
    #
    #         if ann.get('iscrowd', False):
    #             instance['ignore_flag'] = 1
    #         else:
    #             instance['ignore_flag'] = 0
    #         instance['bbox'] = bbox
    #         instance['bbox_label'] = self.cat2label[ann['category_id']]
    #
    #         if ann.get('segmentation', None):
    #             instance['mask'] = ann['segmentation']
    #
    #         instances.append(instance)
    #     data_info['instances'] = instances
    #     return data_info
    #
    # def filter_data(self) -> List[dict]:
    #     """Filter annotations according to filter_cfg.
    #
    #     Returns:
    #         List[dict]: Filtered results.
    #     """
    #     if self.test_mode:
    #         return self.data_list
    #
    #     if self.filter_cfg is None:
    #         return self.data_list
    #
    #     filter_empty_gt = self.filter_cfg.get('filter_empty_gt', False)
    #     min_size = self.filter_cfg.get('min_size', 0)
    #
    #     # obtain images that contain annotation
    #     ids_with_ann = set(data_info['img_id'] for data_info in self.data_list)
    #     # obtain images that contain annotations of the required categories
    #     ids_in_cat = set()
    #     for i, class_id in enumerate(self.cat_ids):
    #         ids_in_cat |= set(self.cat_img_map[class_id])
    #     # merge the image id sets of the two conditions and use the merged set
    #     # to filter out images if self.filter_empty_gt=True
    #     ids_in_cat &= ids_with_ann
    #
    #     valid_data_infos = []
    #     for i, data_info in enumerate(self.data_list):
    #         img_id = data_info['img_id']
    #         width = data_info['width']
    #         height = data_info['height']
    #         if filter_empty_gt and img_id not in ids_in_cat:
    #             continue
    #         if min(width, height) >= min_size:
    #             valid_data_infos.append(data_info)
    #
    #     return valid_data_infos
    #
    # # def filter_clear_data(self) -> List[dict]:
    # #     """Filter annotations according to filter_cfg.
    # #
    # #     Returns:
    # #         List[dict]: Filtered results.
    # #     """
    # #     if self.test_mode:
    # #         return self.clear_data_list
    # #
    # #     if self.filter_cfg is None:
    # #         return self.clear_data_list
    # #
    # #     filter_empty_gt = self.filter_cfg.get('filter_empty_gt', False)
    # #     min_size = self.filter_cfg.get('min_size', 0)
    # #
    # #     # obtain images that contain annotation
    # #     ids_with_ann = set(data_info['img_id'] for data_info in self.clear_data_list)
    # #     # obtain images that contain annotations of the required categories
    # #     ids_in_cat = set()
    # #     for i, class_id in enumerate(self.cat_ids):
    # #         ids_in_cat |= set(self.cat_img_map[class_id])
    # #     # merge the image id sets of the two conditions and use the merged set
    # #     # to filter out images if self.filter_empty_gt=True
    # #     ids_in_cat &= ids_with_ann
    # #
    # #     valid_data_infos = []
    # #     for i, data_info in enumerate(self.clear_data_list):
    # #         img_id = data_info['img_id']
    # #         width = data_info['width']
    # #         height = data_info['height']
    # #         if filter_empty_gt and img_id not in ids_in_cat:
    # #             continue
    # #         if min(width, height) >= min_size:
    # #             valid_data_infos.append(data_info)
    # #
    # #     return valid_data_infos
    #
    # def prepare_data(self, idx) -> Any:
    #     """Get data processed by ``self.pipeline``.
    #
    #     Args:
    #         idx (int): The index of ``data_info``.
    #
    #     Returns:
    #         Any: Depends on ``self.pipeline``.
    #     """
    #     data_info = self.get_data_info(idx)
    #     return self.pipeline(data_info)
    #
    # # def prepare_clear_data(self, idx) -> Any:
    # #     """Get data processed by ``self.pipeline``.
    # #
    # #     Args:
    # #         idx (int): The index of ``data_info``.
    # #
    # #     Returns:
    # #         Any: Depends on ``self.pipeline``.
    # #     """
    # #     data_info = self.get_clear_data_info(idx)
    # #     return self.pipeline_clear(data_info)
    #
    # def __getitem__(self, idx: int) -> dict:
    #     """Get the idx-th image and data information of dataset after
    #     ``self.pipeline``, and ``full_init`` will be called if the dataset has
    #     not been fully initialized.
    #
    #     During training phase, if ``self.pipeline`` get ``None``,
    #     ``self._rand_another`` will be called until a valid image is fetched or
    #      the maximum limit of refetech is reached.
    #
    #     Args:
    #         idx (int): The index of self.data_list.
    #
    #     Returns:
    #         dict: The idx-th image and data information of dataset after
    #         ``self.pipeline``.
    #     """
    #     # Performing full initialization by calling `__getitem__` will consume
    #     # extra memory. If a dataset is not fully initialized by setting
    #     # `lazy_init=True` and then fed into the dataloader. Different workers
    #     # will simultaneously read and parse the annotation. It will cost more
    #     # time and memory, although this may work. Therefore, it is recommended
    #     # to manually call `full_init` before dataset fed into dataloader to
    #     # ensure all workers use shared RAM from master process.
    #     if not self._fully_initialized:
    #         print_log(
    #             'Please call `full_init()` method manually to accelerate '
    #             'the speed.',
    #             logger='current',
    #             level=logging.WARNING)
    #         self.full_init()
    #
    #     if self.test_mode:
    #         data = self.prepare_data(idx)
    #         if data is None:
    #             raise Exception('Test time pipline should not get `None` '
    #                             'data_sample')
    #         return data
    #
    #     for _ in range(self.max_refetch + 1):
    #         data = self.prepare_data(idx)
    #         # Broken images or random augmentations may cause the returned data
    #         # to be None
    #         if data is None:
    #             idx = self._rand_another()
    #             continue
    #         return data
    #
    #     raise Exception(f'Cannot find valid image after {self.max_refetch}! '
    #                     'Please check your image path and pipeline')
    #
    # # def _serialize_clear_data(self) -> Tuple[np.ndarray, np.ndarray]:
    # #     """Serialize ``self.data_list`` to save memory when launching multiple
    # #     workers in data loading. This function will be called in ``full_init``.
    # #
    # #     Hold memory using serialized objects, and data loader workers can use
    # #     shared RAM from master process instead of making a copy.
    # #
    # #     Returns:
    # #         Tuple[np.ndarray, np.ndarray]: Serialized result and corresponding
    # #         address.
    # #     """
    # #
    # #     def _serialize(data):
    # #         buffer = pickle.dumps(data, protocol=4)
    # #         return np.frombuffer(buffer, dtype=np.uint8)
    # #
    # #     # Serialize data information list avoid making multiple copies of
    # #     # `self.data_list` when iterate `import torch.utils.data.dataloader`
    # #     # with multiple workers.
    # #     data_list = [_serialize(x) for x in self.clear_data_list]
    # #     address_list = np.asarray([len(x) for x in data_list], dtype=np.int64)
    # #     data_address: np.ndarray = np.cumsum(address_list)
    # #     # TODO Check if np.concatenate is necessary
    # #     data_bytes = np.concatenate(data_list)
    # #     # Empty cache for preventing making multiple copies of
    # #     # `self.data_info` when loading data multi-processes.
    # #     self.clear_data_list.clear()
    # #     gc.collect()
    # #     return data_bytes, data_address
