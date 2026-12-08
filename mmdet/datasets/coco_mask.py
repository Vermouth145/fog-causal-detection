# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os.path as osp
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
class CocoHazyClearMaskDataset(CocoDataset):
    """Dataset for COCO."""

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
            filename_mask = filename.split("_0.")[0] + '_mask.png'
            filename_clear = filename.split("_0.")[0] + '.jpg'
            item['mask_img_path'] = osp.join(self.data_prefix['img'], filename_mask)
            item['clear_img_path'] = osp.join(self.data_prefix['img'], filename_clear)

        return data_list

    def get_data_info(self, idx: int) -> dict:
        # 调用父类方法获取数据信息
        data_info = super().get_data_info(idx)

        # 添加有雾和mask图像的路径
        data_info['mask_img_path'] = self.data_list[idx]['mask_img_path']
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
class CocoMaskDataset(CocoDataset):
    """Dataset for COCO."""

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
            filename_mask = filename.split("_0.")[0] + '_mask.png'
            item['mask_img_path'] = osp.join(self.data_prefix['img'], filename_mask)

        return data_list

    def get_data_info(self, idx: int) -> dict:
        # 调用父类方法获取数据信息
        data_info = super().get_data_info(idx)

        # 添加有雾和mask图像的路径
        data_info['mask_img_path'] = self.data_list[idx]['mask_img_path']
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
class CocoMaskCFDataset(CocoDataset):
    """Dataset for COCO."""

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
            filename_mask = filename.split("_0.")[0] + '_mask.png'
            filename_cf = filename.split(".jpg")[0] + "_cf.jpg"
            item['mask_img_path'] = osp.join(self.data_prefix['img'], filename_mask)
            item['cf_img_path'] = osp.join(self.data_prefix['img'], filename_cf)

        return data_list

    def get_data_info(self, idx: int) -> dict:
        # 调用父类方法获取数据信息
        data_info = super().get_data_info(idx)

        # 添加有雾和mask图像的路径
        data_info['mask_img_path'] = self.data_list[idx]['mask_img_path']
        data_info['cf_img_path'] = self.data_list[idx]['cf_img_path']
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
class RTTSMaskDataset(CocoDataset):
    """Dataset for COCO."""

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
            filename_mask = filename.split(".")[0] + '_mask.png'
            item['mask_img_path'] = osp.join(self.data_prefix['img'], filename_mask)

        return data_list

    def get_data_info(self, idx: int) -> dict:
        # 调用父类方法获取数据信息
        data_info = super().get_data_info(idx)

        # 添加有雾和mask图像的路径
        data_info['mask_img_path'] = self.data_list[idx]['mask_img_path']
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