import torch
import os
import random
import json
import cv2
from PIL import Image
import numpy as np
from tqdm import tqdm
import itertools


class BurstDataset(torch.utils.data.Dataset):
    """ burst super-resolution dataset. """
    def __init__(self, image_path, score_path, target_size=512,split='train', num = 20):
        """
        args:
            root : path of the root directory:
            burst_size : Burst size. Maximum allowed burst size is 14.
            crop_sz: Size of the extracted crop. Maximum allowed crop size is 80
            center_crop: Whether to extract a random crop, or a centered crop.
            random_flip: Whether to apply random horizontal and vertical flip
            split: Can be 'train' or 'val'
        """
        # assert burst_size <= 14, 'burst_sz must be less than or equal to 14'
        # assert crop_sz <= 80, 'crop_sz must be less than or equal to 80'
        assert split in ['train', 'val','test']
        super().__init__()
        self.num = num
        self.target_size = target_size
        self.split = split

        self.image_path = os.path.join(image_path,split)
        self.score_path = score_path
        self.burst_list = []

    def img_resize(self,img):
        h, w= img.shape[0],img.shape[1]
        if h > w:
            new_h = self.target_size
            new_w = int(w * self.target_size / h)
            pad_left = (self.target_size - new_w) // 2
            pad_right = self.target_size - new_w - pad_left
            if w>self.target_size:
                resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            padded_img = cv2.copyMakeBorder(resized_img, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
        else:
            new_w = self.target_size
            new_h = int(h * self.target_size / w)
            pad_top = (self.target_size - new_h) // 2
            pad_bottom = self.target_size - new_h - pad_top
            if w>self.target_size:
                resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            padded_img = cv2.copyMakeBorder(resized_img, pad_top, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=0)

        # 调整形状为[3, 256, 256]
        # final_img = padded_img.transpose(2, 0, 1)
        return padded_img

    def load_json(self):
        pass

    def load_image(self):
        pass
    
    def _sample_(self,num):
        ids = random.sample(range(num),k=num)
        return ids

    def __len__(self):
        # if self.split == "train":
        #     return len(self.name_list)
        # else:
        return len(self.burst_list)
    
    def normalize(self,img):
        rgb_mean = (0.4488, 0.4371, 0.4040)
        self.mean = torch.Tensor(rgb_mean).view(3, 1, 1)
        self.std =torch.Tensor(0.229, 0.224, 0.225)
        img -= self.mean
        img /= self.std
        return img
    
    def __getitem__(self, index):
        # if self.split == "train":
        #     index = index*13 + random.randint(0,12)
        exp = self.burst_list[index]
        scores = exp['score']
        # ids = self._sample_(14)
        burst = self.load_image(exp)    # [ref,burst]
        # ref = exp["ref"]
        # ids.remove(ref)
        # ids = [i if i < ref else i - 1 for i in ids]
        # rank=exp['rank']
        # new_rank = [0 for _ in range(len(rank))]
        # for i in range(len(rank)):
        #     if rank[i]>ref:
        #         new_rank[rank[i]-1] = i
        #     else:
        #         new_rank[rank[i]] = i
        # rank = new_rank
        # rank = [rank[i] for i in ids]
        # scores = [score[i] for i in ids]
        # group = exp['group']
        # tar = exp['tar_g']
        # mask = [[1 if x == i else 0 for x in tar] for i in range(4)]
        info = {"score":torch.tensor(scores),"name":exp["name"]}

        return burst, info

if __name__ == '__main__':
    json_path = "/mnt/disk10T/home/liangxiaoye/grad_proj/code/BPA/result_BPA.json"
    data_path = "/mnt/disk10T/home/liangxiaoye/grad_proj/dataset/HDR/8item/noisy_png"
    dataloader = BurstDataset(data_path,json_path) 
    for (image,gt) in dataloader:
        pass


