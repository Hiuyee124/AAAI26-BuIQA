import torch
import os
import random
import json
import cv2
from tqdm import tqdm
from .base import BurstDataset
from torch.utils import data
from torchvision import transforms
import numpy as np
import torch
from PIL import Image
import itertools

# PhotoTraige
class SPAQDataset(BurstDataset):
    """ burst super-resolution dataset. """
    def __init__(self, image_path, score_path,target_size=256, split='train',num = 20):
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
        super().__init__(image_path, score_path,target_size,split,num)
        self.split = split
        self.num = num
        self.img_list = {}
        self.name_list = []
        self.burst_list = []
        self.load_json()

    def load_json(self):
        imgs = 0
        # lenth_sum = [0 for _ in range(10)]
        with open(self.score_path, "r") as file:
            data = json.load(file)
        for burst in data:
            
            # if lenth is not 2:
            #     continue
            name = burst
            if name not in os.listdir(self.image_path):
                continue
            score = data[burst]["score"]
            max_s = max(score)
            min_s = min(score)
            score = [(s-min_s)/(max_s-min_s) for s in score]
            score = [s-score[0] for s in score]
            if len(score)<2:
                continue
            
            self.burst_list.append({"name":burst,"score":score,
                                            "lenth":len(score),"img_path":data[burst]["name"]})



    def load_image(self,exp):
        dir = exp["name"]
        bursts = []
        for burst_name in os.listdir(os.path.join(self.image_path,dir)):
            if burst_name not in exp["img_path"]:
                continue
            img = Image.open(os.path.join(self.image_path,dir,burst_name)).convert('RGB')
            # img =  cv2.imread(os.path.join(self.image_path,burst_name))
            img = np.array(img).astype(np.float32)
            img /= 255.0
            img -= (0.485, 0.456, 0.406)
            img /= (0.229, 0.224, 0.225)
            img = self.img_resize(img)
            img = np.array(img).transpose((2, 0, 1))
            img = torch.from_numpy(img).float()
            bursts.append(img)
        return torch.stack(bursts, dim=0)
        




