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
class PhotoTraigeDataset(BurstDataset):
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
        self.data_path = image_path
        self.split = split
        self.num = num
        self.image_path = os.path.join(self.data_path,"train_val_imgs")
        self.img_list = {}
        self.name_list = []
        self.burst_list = []
        self.make_shuffle_path()
        self.load_json()

    def make_shuffle_path(self):
        txt_path = os.path.join(self.data_path,f"{self.split}_list_resplit.txt")
        with open(txt_path, 'r') as file:
            lines = file.readlines()
            for line in lines:
                # 使用split()函数分割每行的数据，并将其转换为浮点数
                row = list(map(int, line.split()))
                name = str(int(row[0])).zfill(6)
                if name not in self.name_list :
                    self.name_list.append(name)
                # rank = row[1:]
                # self.burst_list.append({"name":name,"idx":rank,"rank":[x for x in range(0,len(rank),1)],
                #                     "lenth":len(rank)})   
        print(f"{self.split} data:{str(len(self.name_list))}")

    def load_json(self):
        # lenth_sum = [0 for _ in range(10)]
        imgs = 0
        with open(self.score_path, "r") as file:
            data = json.load(file)
        for burst in data:
            lenth = burst["SERIES_SIZE"]
            # if lenth is not 2:
            #     continue
            name = burst["SERIES_ID"]
            burst_name = str(name).zfill(6)
            if burst_name not in self.name_list:
                continue
            score = burst["Bradley_Terry"]
            score = [(i-min(score))/((max(score)-min(score))) for i in score]
            imgs+=len(score)
            # lenth_sum[lenth-1]+=1
            rank = burst["RANK"]
            new_rank = [0 for _ in range(len(rank))]
            for i in range(len(rank)):
                new_rank[rank[i]-1] = i
            self.burst_list.append({"name":str(name),"score":score,"rank":rank,
                                    "lenth":lenth})
        print(self.split,len(self.burst_list),imgs)


    def load_image(self,exp):
        bursts_name = [str(exp["name"]).zfill(6)+"-"+str(i+1).zfill(2)+".JPG" for i in range(exp["lenth"])]
        bursts = []
        for burst_name in bursts_name:
            img = Image.open(os.path.join(self.image_path,burst_name)).convert('RGB')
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
        

if __name__ == '__main__':
    json_path = "/mnt/disk10T/home/liangxiaoye/grad_proj/dataset/Photo-Triage/train_val/score.json"
    data_path = "/mnt/disk10T/home/liangxiaoye/grad_proj/dataset/Photo-Triage/train_val/train_val_imgs"
    dataloader = PhotoTraigeDataset(data_path,json_path) 
    for (image,gt) in dataloader:
        pass


