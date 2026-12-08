import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import os
import argparse
from PIL import Image
from pathlib import Path

import numpy as np
import cv2

import xml.etree.ElementTree as ET

checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))

def get(root, name):
    vars = root.findall(name)
    return vars

def get_and_check(root, name, length):
    vars = root.findall(name)
    if len(vars) == 0:
        raise ValueError("Can not find %s in %s." % (name, root.tag))
    if length > 0 and len(vars) != length:
        raise ValueError(
            "The size of %s is supposed to be %d, but is %d."
            % (name, length, len(vars))
        )
    if length == 1:
        vars = vars[0]
    return vars

def keep_cc_inside_gt_boxes(binary_mask, gt_boxes):
    """
    只保留与任意 GT box 有交集的连通域

    Args:
        binary_mask: uint8, shape [H, W], value 0 / 255
        gt_boxes: ndarray, shape [N, 4], [xmin, ymin, xmax, ymax]
    """
    mask = (binary_mask > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    if num_labels <= 1:
        return binary_mask

    H, W = mask.shape
    keep_mask = np.zeros((H, W), dtype=np.uint8)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]

        # 连通域 bounding box
        cc_xmin = x
        cc_ymin = y
        cc_xmax = x + w
        cc_ymax = y + h

        # 判断是否落在任一 GT box 内（有交集即可）
        for gxmin, gymin, gxmax, gymax in gt_boxes:
            inter_xmin = max(cc_xmin, gxmin)
            inter_ymin = max(cc_ymin, gymin)
            inter_xmax = min(cc_xmax, gxmax)
            inter_ymax = min(cc_ymax, gymax)

            if inter_xmax > inter_xmin and inter_ymax > inter_ymin:
                keep_mask[labels == label] = 255
                break

    return keep_mask

def seg_single_img(img_src, ann_src, binary_mask_dst):
    os.makedirs(binary_mask_dst, exist_ok=True)

    img_files = sorted([os.path.join(img_src, f) for f in os.listdir(img_src)])
    for img_file in img_files:
        file_prefix = img_file.split("/")[-1].split(".")[0]
        xml_file = args.xml_folder + "/" + file_prefix + ".xml"
        binary_mask_file = os.path.join(binary_mask_dst, file_prefix + ".png")
        image = Image.open(img_file)
        image = np.array(image.convert("RGB"))
        predictor.set_image(image)

        # read xml info to get boxes
        tree = ET.parse(xml_file)
        root = tree.getroot()

        input_boxes = []
        for obj in get(root, "object"):
            bndbox = get_and_check(obj, "bndbox", 1)
            xmin = int(float(get_and_check(bndbox, "xmin", 1).text)) - 1
            ymin = int(float(get_and_check(bndbox, "ymin", 1).text)) - 1
            xmax = int(float(get_and_check(bndbox, "xmax", 1).text))
            ymax = int(float(get_and_check(bndbox, "ymax", 1).text))
            if (xmax <= xmin or ymax <= ymin):
                print(ann_src)
            assert xmax >= xmin
            assert ymax >= ymin

            input_boxes.append([xmin, ymin, xmax, ymax])

        # --- 无目标情况 ---
        if len(input_boxes) == 0:
            print(f"[INFO] {img_file} 没有任何目标，生成全黑mask。")
            h, w = image.shape[:2]
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.imwrite(binary_mask_file, empty_mask)
            continue

        input_boxes = np.array(input_boxes)

        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_boxes,
            multimask_output=False,
        )

        masks = masks.astype(np.uint8)
        # 1. 在 batch 维度上做异或累积
        if masks.shape[0] != 1:
            merged_mask = np.bitwise_xor.reduce(masks, axis=0)  # shape -> [1, H, W]
        # 2. 去掉通道维度，得到 [H, W]
            final_mask = merged_mask.squeeze(0).astype(np.uint8) * 255

            final_mask = keep_cc_inside_gt_boxes(final_mask, input_boxes)

            # 3. 保存为二值图像
            cv2.imwrite(binary_mask_file, final_mask)
        else:
            merged_mask = np.bitwise_xor.reduce(masks, axis=0)  # shape -> [1, H, W]
            final_mask = merged_mask.astype(np.uint8) * 255
            cv2.imwrite(binary_mask_file, final_mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_folder", type=str,
                        # default=r'/data/qinhui/data/VOC_filtered_5classes/trainval/JPEGImages'
                        # default=r'/data/qinhui/data/cityscapes/leftImg8bit_train'
                        default=r'/data/qinhui/data/RTTS/RTTS_split2/train/JPEGImages'
                        )
    parser.add_argument("--xml_folder", type=str,
                        # default=r'/data/qinhui/data/VOC_filtered_5classes/trainval/Annotations'
                        # default=r'/data/qinhui/data/cityscapes/train_Annotations'
                        default=r'/data/qinhui/data/RTTS/RTTS_split2/train/Annotations'
    )
    parser.add_argument("--binary_mask_dst_folder", type=str,
                        # default=r'/data/qinhui/data/VOC_filtered_5classes/trainval/JPEGImages_masks_sam2'
                        # default=r'/data/qinhui/data/cityscapes/leftImg8bit_train_masks_sam2'
                        default=r'/data/qinhui/data/RTTS/coco_fmt2/train_masks_sam2'
                        )
    args = parser.parse_args()

    seg_single_img(args.img_folder, args.xml_folder, args.binary_mask_dst_folder)

