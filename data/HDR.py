import torch
import os
import random
import json
import cv2
from PIL import Image
import numpy as np
from tqdm import tqdm
from .base import BurstDataset
import itertools

# HDR
class HDRDataset(BurstDataset):
    """ burst super-resolution dataset. """
    def __init__(self, image_path, score_path,target_size=224, split='train',num = 2):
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
        super().__init__(image_path, score_path,target_size,split,num)
        self.name_list = []
        self.burst_list = []
        self.load_json()
    
    def preprocess_score(self,score):
        # 如果数值太集中，则除去异常值，重新归一化
        id = np.argsort(score)
        if len(score) < 3:
            return score
        if (sum(score)-1)/len(score)<0.2:
            score = [s*0.5/score[id[-2]] for s in score]
            score[id[-1]] = 1.0
        elif sum(score)/len(score)>0.8:
            min_score = score[id[1]]
            score = [(s-min_score)*0.5/(1-min_score)+0.5 for s in score]
            score[id[0]]=0.
        return score
    
    def load_json(self):
        for i in os.listdir(self.image_path):
            self.name_list.append(i)
        ann = 0
        imgs = 0
        with open(self.score_path, "r") as file:
            data = json.load(file)
        for name in self.name_list:
            if name == '0272_20160521_145117_858':
                continue
            score = []
            idx = [0]
            try:
                for i in data[name][0]["score"]:
                    idx.append(int(i))
                    score.append(data[name][0]["score"][i])
            except:
                for i in data[name]["score"]:
                    idx.append(int(i))
                    score.append(data[name]["score"][i])
            score = np.array(score)
            ann+=len(score)
            imgs += len(score)+1
            rank = [0 for _ in range(len(score))]
            score = self.preprocess_score(score)
            # for i in range(len(score)):
            #     rank[rank_0[i]-1] = i
            self.burst_list.append({"name":name,"score":score,"idx":idx})
        print(self.split,len(self.burst_list),ann,imgs)
            # for ids in itertools.combinations(range(len(rank)), 2):
            #     self.samples_list.append({"name":name,"ids":ids,"score":[score[ids[0]],score[ids[1]],],"rank":[rank_0[ids[0]],rank_0[ids[1]]]})

    def load_image(self,exp):
        name = exp["name"]
        bursts_path = [os.path.join(name,f"payload_N00{str(i)}_noisy.png") for i in exp["idx"]]
        bursts = []
        for burst_path in bursts_path:
            img = Image.open(os.path.join(self.image_path,burst_path)).convert('RGB')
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
    


