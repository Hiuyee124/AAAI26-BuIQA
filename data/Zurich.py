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

def custom_normalization(input_data, threshold=0.11):
    """
    对输入数据进行自定义分段归一化处理，支持数组或字典输入
    
    参数:
    input_data (list/dict): 输入数据，可以是数组或字典
    threshold (float): 阈值，用于判断何时需要重新归一化
    
    返回:
    list: 处理后的分数数组
    int: 标记是否进行了重新归一化(1表示进行了，0表示未进行)
    """
    # 判断输入类型并提取值和原始顺序
    if isinstance(input_data, dict):
        # 字典输入：记录原始键顺序
        original_keys = list(input_data.keys())
        values = list(input_data.values())
    elif isinstance(input_data, list):
        # 数组输入：记录原始索引作为键
        original_keys = list(range(len(input_data)))
        values = input_data.copy()
    else:
        raise TypeError("输入类型必须是列表或字典")
    
    # 按值从大到小排序，并记录原始索引
    sorted_indices = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    sorted_values = [values[i] for i in sorted_indices]
    
    # 初始化结果列表
    normalized_values = [sorted_values[0]]  # 第一个值保持不变
    mark = 0
    
    # 处理剩余的值
    for i in range(1, len(sorted_values)):
        prev_value = sorted_values[i-1]
        current_value = sorted_values[i]
        
        # 检查是否需要重新归一化
        if prev_value - current_value > 0.2:
            # 需要重新归一化的起始索引
            start_idx = i
            # 获取需要归一化的值
            values_to_normalize = sorted_values[start_idx:]
            # 计算新的最大值和最小值
            new_max = prev_value - 0.11
            new_min = 0.0
            
            # 执行归一化
            if max(values_to_normalize) - min(values_to_normalize) > 1e-10:
                normalized_segment = [
                    round(new_min + (v - min(values_to_normalize)) / 
                    (max(values_to_normalize) - min(values_to_normalize)) * 
                    (new_max - new_min),6)
                    for v in values_to_normalize
                ]
            else:
                normalized_segment = [new_min] * len(values_to_normalize)
            
            # 更新结果列表并标记
            normalized_values = normalized_values[:start_idx] + normalized_segment
            mark = 1
            break  # 只进行一次重新归一化
        else:
            # 不需要重新归一化，保持原值
            normalized_values.append(current_value)
    
    # 恢复原始顺序
    # 创建排序后的索引到归一化值的映射
    index_to_normalized = {sorted_idx: norm_val for sorted_idx, norm_val in zip(sorted_indices, normalized_values)}
    
    # 按原始顺序构建结果
    if isinstance(input_data, dict):
        # 字典输入：返回字典
        result = [index_to_normalized[i] for i, key in enumerate(original_keys)]
    else:
        # 数组输入：返回数组
        result = [index_to_normalized[i] for i in original_keys]
    
    return result, mark

class ZurichDataset(BurstDataset):
    """ burst super-resolution dataset. """
    def __init__(self, image_path, score_path,target_size=256, split='train',num = 2):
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
        

    def load_json(self):
        for i in os.listdir(self.image_path):
            self.name_list.append(i)
        ann = 0
        imgs = 0
        with open(self.score_path, "r") as file:
            data = json.load(file)
        for name in self.name_list:
            score = []
            idx = [0]
            # rank_0 = data[name]["rank"]
            
            try:
                # score = data[name][0]["score"]
                # mark = 1
                # times = 0
                # while mark==1 and times<10:
                #     score,mark = custom_normalization(score)
                #     times+=1
                for i in data[name][0]["score"]:
                    idx.append(int(i))
                    score.append(data[name][0]["score"][i])
                score = np.array(score)
                # score = [s*20 for s in score]
                if min(score)==max(score):
                    continue
                # # score = score/sum(score)
                # ann+=len(score)
                # imgs += len(score)+1
                # if min(score)==max(score):
                #     continue
                # rank = [0 for _ in range(len(score))]
                # for i in range(len(score)):
                #     rank[rank_0[i]-1] = i
                self.burst_list.append({"name":name,"score":score,"tar_g":data[name][0]["tar_g"], "idx":range(14)})
            except:
                continue
        print(self.split,len(self.burst_list),ann,imgs)
            # for ids in itertools.combinations(range(len(rank)), 2):
            #     self.samples_list.append({"name":name,"ids":ids,"score":[score[ids[0]],score[ids[1]],],"rank":[rank_0[ids[0]],rank_0[ids[1]]]})

    def load_image(self,exp):
        name = exp["name"]
        bursts_path = [os.path.join(name,f"frame_{str(i).zfill(3)}.png") for i in exp["idx"]]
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
    


