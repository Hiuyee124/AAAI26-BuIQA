import torch
import os
import json
import cv2
from PIL import Image
import numpy as np
from tqdm import tqdm
from .base import BurstDataset
import pickle as pkl
import itertools

class SamsungRAWImage:
    @staticmethod
    def load(path):
        im_raw = cv2.imread('{}/im_raw.png'.format(path), cv2.IMREAD_UNCHANGED)
        im_raw = np.transpose(im_raw, (2, 0, 1)).astype(np.int16)
        im_raw = torch.from_numpy(im_raw)

        meta_data = pkl.load(open('{}/meta_info.pkl'.format(path), "rb", -1))

        return SamsungRAWImage(im_raw, meta_data['black_level'], meta_data['cam_wb'],
                               meta_data['daylight_wb'], meta_data['color_matrix'], meta_data['exif_data'],
                               meta_data.get('crop_info', None), meta_data.get('im_preview', None))

    def __init__(self, im_raw, black_level, cam_wb, daylight_wb, color_matrix, exif_data, crop_info=None,
                 im_preview=None):
        self.im_raw = im_raw

        self.black_level = black_level
        self.cam_wb = cam_wb
        self.daylight_wb = daylight_wb
        self.color_matrix = color_matrix
        self.exif_data = exif_data
        self.crop_info = crop_info
        self.im_preview = im_preview

        self.norm_factor = 1023.0

    def get_all_meta_data(self):
        return {'black_level': self.black_level, 'cam_wb': self.cam_wb, 'daylight_wb': self.daylight_wb,
                'color_matrix': self.color_matrix.tolist()}

    def get_exposure_time(self):
        return self.exif_data['Image ExposureTime'].values[0].decimal()

    def get_noise_profile(self):
        noise = self.exif_data['Image Tag 0xC761'].values
        noise = [n[0] for n in noise]
        noise = np.array(noise).reshape(3, 2)
        return noise

    def get_f_number(self):
        return self.exif_data['Image FNumber'].values[0].decimal()

    def get_iso(self):
        return self.exif_data['Image ISOSpeedRatings'].values[0]

    def get_image_data(self, substract_black_level=False, white_balance=False, normalize=False):
        im_raw = self.im_raw.float()

        if substract_black_level:
            im_raw = im_raw - torch.tensor(self.black_level).view(4, 1, 1)

        if white_balance:
            im_raw = im_raw * torch.tensor(self.cam_wb).view(4, 1, 1)

        if normalize:
            im_raw = im_raw / self.norm_factor


        return im_raw

    def shape(self):
        shape = (4, self.im_raw.shape[1], self.im_raw.shape[2])
        return shape

    def crop_image(self, r1, r2, c1, c2):
        self.im_raw = self.im_raw[:, r1:r2, c1:c2]

    def get_crop(self, r1, r2, c1, c2):
        im_raw = self.im_raw[:, r1:r2, c1:c2]

        if self.im_preview is not None:
            im_preview = self.im_preview[2*r1:2*r2, 2*c1:2*c2]
        else:
            im_preview = None

        return SamsungRAWImage(im_raw, self.black_level, self.cam_wb, self.daylight_wb, self.color_matrix,
                               self.exif_data, im_preview=im_preview)

    def postprocess(self, return_np=True, norm_factor=None):
        # Convert to rgb
        # im = torch.from_numpy(self.im_raw.astype(np.float32))
        im = self.im_raw

        im = (im - torch.tensor(self.black_level).view(4, 1, 1)) * torch.tensor(self.cam_wb).view(4, 1, 1)

        if norm_factor is None:
            im = im / im.max()
        else:
            im = im / norm_factor

        im = torch.stack((im[0], (im[1] + im[2])/2, im[3]), dim=0)
        # im = torch.stack((im[0], im[1], im[3]), dim=0)

        im_out = im.clamp(0.0, 1.0)

        if return_np:
            im_out = im_out.permute(1, 2, 0).numpy()*255.0
            im_out = im_out.astype(np.uint8)
        return im_out
    
class BurstSRDataset(BurstDataset):
    """ burst super-resolution dataset. """
    def __init__(self, image_path,score_path,num=20 ,split='train',target_size=256):
        # assert burst_size <= 14, 'burst_sz must be less than or equal to 14'
        # assert crop_sz <= 80, 'crop_sz must be less than or equal to 80'
        super().__init__(image_path, score_path,num=num,target_size=target_size,split=split)
        self.name_list = []
        self.samples_list = []
        self.data = []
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
        else:
            second_max = score[id[-2]]
            second_min = score[id[1]]
            if second_max < 0.9 or second_min > 0.1:
                score = [0.01 + (s-second_min)*0.99/(second_max-second_min) for s in score]
                score[id[-1]] = 1.0
                score[id[0]]=0.
        return score
    
    def load_json(self):
        for i in os.listdir(self.image_path):
            self.name_list.append(i)
        with open(self.score_path, "r") as file:
            data = json.load(file)
        groups_len = {}
        for name in self.name_list:
            if name not in data:
                continue 
            exp = data[name]
            for i in range(len(exp)):
                if exp[i]["ref_num"] != 0:
                    continue
                score= []
                for s in exp[i]["score"]:
                    score.append(exp[i]["score"][s])
                
                score = np.array(score)
                if self.split == "train":
                    perm = np.random.permutation(len(score))
                    score = [score[p] for p in perm]
                    idx = [0] + [p+1 for p in perm]
                else:
                    idx = list(range(len(score)+1))
                # idx = np.argsort(score)
                # score = [1-j*1/12 for j in idx]
                # idx = [0]+[j+1 for j in idx]
                
                score = self.preprocess_score(score)
                # score = score/sum(score)
                tar_g = exp[i]["tar_g"]
                group = exp[i]["group"]
                # for s in score:
                #     self.data.append(s)
                self.burst_list.append({"name":name,"ref":exp[i]["ref_num"],"score":score,"tar_g":tar_g,
                                        "idx":idx,"group":group})
                group_len = len(group)
                if group_len not in groups_len:
                    groups_len[group_len]=0
                groups_len[group_len]+=1
        print(self.split,len(self.burst_list))
        # print(groups_len)
        pass
        # self.draw()
            

    def load_image(self,exp):
        name = exp["name"]
        burst_dir = os.path.join(self.image_path,name)
        ref_num = exp["ref"]
        bursts = []
        for i in exp["idx"]:
            burst_path = os.path.join(burst_dir,f"samsung_{str(i).zfill(2)}") 
            raw_image = SamsungRAWImage.load(burst_path)
            # 执行后处理，将RAW图像转换为RGB图像
            img = raw_image.postprocess(return_np=True)
            # cv2.imwrite(save_path+name+str(i)+".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            # cv2.imwrite("init.png",img)
            img = self.img_resize(img)
            img = img.astype('float32')/255.0
            img -= (0.485, 0.456, 0.406)
            img /= (0.229, 0.224, 0.225)
            img = np.array(img).transpose((2, 0, 1))
            burst = torch.from_numpy(img).float()
            if i == ref_num:
                ref = burst
            else:
                bursts.append(burst)
        bursts = [ref]+bursts
        return torch.stack(bursts)
    
    
    # def draw(self):
    #     import matplotlib.pyplot as plt
    #     import numpy as np
    #     # 生成随机数据
    #     data = self.data
    #     # 绘制直方图
    #     plt.hist(data, bins=10, color='purple', edgecolor='black', alpha=0.7)
    #     # 添加标签和标题
    #     plt.xlabel('Value')
    #     plt.ylabel('Frequency')
    #     plt.title('Frequency Distribution Histogram')
    #     # 保存为PNG文件
    #     plt.savefig('histogram.png', dpi=300)
    #     pass
    

if __name__ == '__main__':
    json_path = "/mnt/disk10T/home/liangxiaoye/grad_proj/code/EBSR-main/result_EBSR.json"
    data_path = "/mnt/disk10T/home/liangxiaoye/grad_proj/dataset/dataset/burstSR"
    dataloader = BurstSRDataset(data_path,json_path) 
    for (image,gt,rank) in dataloader:
        pass


