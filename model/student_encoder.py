import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

class DCN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, deformable_groups=1):
        super(DCN, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.deformable_groups = deformable_groups

        # 可变形卷积的权重
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        self.offset_conv = nn.Conv2d(in_channels,18,3,1,1)

        # 初始化权重和偏置
        nn.init.kaiming_uniform_(self.weight, a=1)
        nn.init.zeros_(self.bias)

    def forward(self, x,offset):
        # 生成 offset
        offset = self.offset_conv(x)
        # 应用可变形卷积
        out = deform_conv2d(
            x,
            offset,
            self.weight,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            mask=None # 如果需要 mask，可以在这里传入
        )

        return out


class LightPCD(nn.Module):
    ''' Simplified PCD Alignment with 2 pyramid levels '''
    def __init__(self, nf=32, groups=4, wn=None):
        super(LightPCD, self).__init__()
        # Level 2 (1/2 scale)
        self.L2_offset_conv1 = nn.Conv2d(nf*2, nf, 3, 1, 1)
        self.L2_offset_conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.L2_dcn = DCN(nf, nf, 3, stride=1, padding=1, deformable_groups=groups)
        
        # Level 1 (original scale)
        self.L1_offset_conv1 = nn.Conv2d(nf*2, nf, 3, 1, 1)
        self.L1_offset_conv2 = nn.Conv2d(nf*2, nf, 3, 1, 1)
        self.L1_dcn = DCN(nf, nf, 3, stride=1, padding=1, deformable_groups=groups)
        
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, nbr_fea, ref_fea):
        # L2 alignment
        L2_offset = self.lrelu(self.L2_offset_conv1(torch.cat([nbr_fea[1], ref_fea[1]], 1)))
        L2_offset = self.lrelu(self.L2_offset_conv2(L2_offset))
        L2_aligned = self.L2_dcn(nbr_fea[1], L2_offset)
        
        # L1 alignment
        L1_offset = self.lrelu(self.L1_offset_conv1(torch.cat([nbr_fea[0], ref_fea[0]], 1)))
        L1_offset = self.lrelu(self.L1_offset_conv2(torch.cat([L1_offset, F.interpolate(L2_offset, scale_factor=2)], 1)))
        L1_aligned = self.L1_dcn(nbr_fea[0], L1_offset)  # L1 offset和teacher的计算loss
        
        return L1_aligned,L1_offset

class WideActResBlock(nn.Module):
    def __init__(self, nf=64, wn=None):
        super(WideActResBlock, self).__init__()
        self.res_scale = 1
        body = []
        expand = 6//2
        linear = 0.8/2
        kernel_size = 3
        act=nn.ReLU(True)
        body.append(
            nn.Conv2d(nf, nf*expand, 1, padding=1//2))
        body.append(act)
        body.append(
            nn.Conv2d(nf*expand, int(nf*linear), 1, padding=1//2))
        body.append(act)
        body.append(
            nn.Conv2d(int(nf*linear), nf, kernel_size, padding=kernel_size//2))
        body.append(act)

        self.body = nn.Sequential(*body)

    def forward(self, x):
        res = self.body(x) * self.res_scale
        res += x
        return res
    
class Student_Encoder(nn.Module):
    def __init__(self, in_channel):
        super().__init__()
        nf = in_channel   # Halve feature channels
        self.center = 0
        front_RBs = 2

        # Feature extraction
        self.conv_first = nn.Conv2d(in_channel, nf, 3, 1, 1,bias=True) # 特征提取loss
        self.feature_extract = nn.Sequential(*[WideActResBlock(nf) for _ in range(front_RBs)]) # 特征提取loss
        
        # Alignment
        self.pcd_align = LightPCD(nf=nf, groups=3) # 对齐loss
        
        self.lrelu = nn.ReLU(inplace=True)

    def forward(self, x):
        B = 1
        T, C, H, W = x.shape

        base_feats = self.conv_first(x)
        # feature loss 1
        # Feature extraction
        ext_feats = self.feature_extract(self.lrelu(base_feats))
        # feature loss 2
        l1_feats = ext_feats.view(B,T,-1,H,W)
        l2_feats = F.avg_pool2d(ext_feats, 2).view(B,T,-1,H//2,W//2)

        # Alignment
        ref_feats = [l1_feats[:,self.center].clone(), l2_feats[:,self.center].clone()]
        aligned = []
        offset = []
        for i in range(T):
            nbr_feats = [l1_feats[:,i].clone(), l2_feats[:,i].clone()]
            aligned_fea, offset_fea = self.pcd_align(nbr_feats, ref_feats)
            aligned.append(aligned_fea)
        aligned = torch.stack(aligned, 1)  # [B,T,C,H,W]
        # loss = torch.mean(torch.abs(aligned - ref_feats[0].unsqueeze(1)))  # 对齐loss
        return aligned
    