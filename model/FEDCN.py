from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.Resnet50 import make_network as res
from model.Resnet18 import make_network
from model.swin_transformer import SwinTransformerV2
from model.student_encoder import Student_Encoder
from model.VGGnet16 import VGG

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConvModule(nn.Module):
    def __init__(self):
        super(ConvModule, self).__init__()
        # 定义第一个3x3卷积层
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(3)
        # 定义第二个3x3卷积层
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(3)
    
    def forward(self, x):
        # 应用第一个卷积层和ReLU激活函数
        x = F.relu(self.bn1(self.conv1(x)))
        # 应用第二个卷积层和ReLU激活函数
        x = F.relu(self.bn2(self.conv2(x)))
        return x
    
    
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0,is_pool = False,is_relu=True):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise_first = True
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        self.relu = nn.ReLU()
        self.is_pool = is_pool
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.is_relu=is_relu
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        if self.is_relu:
            x = self.relu(x)
        x = self.pointwise(x)
        x = self.bn2(x)
        if self.is_relu:
            x = self.relu(x)
        if self.is_pool:
            x = self.pool(x)
        return x
    

class SoftGatingFusion(nn.Module):
    def __init__(self, input_dims, output_dim):
        super(SoftGatingFusion, self).__init__()
        self.input_dims = input_dims
        self.output_dim = output_dim
        self.conv =DepthwiseSeparableConv(in_channels=3,out_channels=1,kernel_size=3,stride=1,padding=1,is_pool=False)
        self.fc = nn.Linear(input_dims,output_dim)
        self.T = nn.Parameter(torch.tensor(0.1, requires_grad=True))
        # self.gate_weights = nn.Parameter(torch.tensor([0.25,0.25,0.25,0.25], requires_grad=True))


    def forward(self, prompt, features,T):
        prompt = F.adaptive_max_pool2d(self.conv(prompt),(40,40)).view(T,-1)
        prompt = torch.mean(self.fc(prompt[1:]),dim=0)
        
        gate_weights = F.softmax(prompt/self.T , dim=0)

        # 加权求和融合特征
        fused_feature = [features[i]*gate_weights[i] for i in range(4)]
        return torch.cat(fused_feature,dim=1)

class CrossAttention(nn.Module):
    def __init__(self, embed_dim):
        super(CrossAttention, self).__init__()
        self.embed_dim = embed_dim
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x1, x2):
        # x1: (B, H1*W1, C)
        # x2: (B, H2*W2, C)
        Q = self.query(x1)  # (B, H1*W1, C)
        K = self.key(x2)    # (B, H2*W2, C)
        V = self.value(x2)  # (B, H2*W2, C)

        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.embed_dim ** 0.5)  # (B, H1*W1, H2*W2)
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, H1*W1, H2*W2)

        # Weighted sum
        output = torch.matmul(attn_weights, V)  # (B, H1*W1, C)
        return output
      
class BQA(nn.Module): 
    def __init__(self,img_size,args,fusion_mode="cat",
                 **kwargs):
        super(BQA,self).__init__()
        self.data_type = True if args.data in ["PhotoTraige","SPAQ","fldd"] else False
        self.is_gate = args.D
        # self.is_adapter = args.E
        self.is_adapter = False
        self.is_prompt = args.B
        self.dist_fea = 80
        self.img_size = img_size
        self.model = args.model
        if self.model=="res":
            self.process_one_image = res()
            head_input = 3840
        elif self.model =="swin":
            self.process_one_image = SwinTransformerV2()
            self.load_ST_dict()
            head_input=2112
        elif self.model=="vgg":
            self.process_one_image = VGG([2,2,3,3,3])
            head_input=512
        else:
            self.process_one_image = make_network()
            head_input=960
        self.head = nn.Sequential(
                    nn.BatchNorm1d(head_input),
                    nn.Linear(head_input, 256, bias=True),
                    nn.BatchNorm1d(256),
                    nn.GELU(),
                    # nn.Dropout(0.5),
                    nn.Linear(256, 64, bias=True),
                    nn.BatchNorm1d(64),
                    nn.GELU(),
                    # nn.Dropout(0.5),
                    nn.Linear(64, 1, bias=True),
                     )
        self.prompt_encoder = Student_Encoder(3)
        self.layernorm = nn.LayerNorm([self.img_size,self.img_size])
        self.avgpool = nn.AdaptiveAvgPool2d(self.dist_fea)
        self.conv_dist_0 = DepthwiseSeparableConv(in_channels=512,out_channels=1,kernel_size=3,stride=1,padding=1,is_relu=False)
        self.conv_dist_1 = DepthwiseSeparableConv(in_channels=3,out_channels=1,kernel_size=3,stride=1,padding=1,is_relu=False)
        self.fc_dist = nn.Linear(self.dist_fea*self.dist_fea, 1, bias=True) # 或者理解成关注度图，算mse
        self.conv1 = DepthwiseSeparableConv(in_channels=6,out_channels=3,kernel_size=3,stride=1,padding=1,is_relu=False)

        if self.is_adapter:
            self.adapter1 = nn.Sequential(DepthwiseSeparableConv(in_channels=3,out_channels=96,kernel_size=3,stride=1,padding=1,is_pool=True),
                                          nn.AdaptiveAvgPool2d((64,64)))
            self.adapter2 = nn.Sequential(DepthwiseSeparableConv(in_channels=96,out_channels=192,kernel_size=3,stride=1,padding=1,is_pool=True))
            self.adapter3 = nn.Sequential(DepthwiseSeparableConv(in_channels=192,out_channels=384,kernel_size=3,stride=1,padding=1,is_pool=True))
            self.adapter4 = nn.Sequential(DepthwiseSeparableConv(in_channels=384,out_channels=768,kernel_size=3,stride=1,padding=1,is_pool=True))
        if self.is_gate:
            self.gate = SoftGatingFusion(1600,4)    
        
        self.flatten = nn.Flatten(2,3)

    def load_ST_dict(self):
        ckpt_path = _PROJECT_ROOT / "pretrained_model" / "swinv2_small_patch4_window8_256.pth"
        pretrain_dict = torch.load(ckpt_path, map_location="cpu")
        self.process_one_image.load_state_dict(pretrain_dict['model'],strict=False)
        # 冻结参数
        for param in self.process_one_image.parameters():
            param.requires_grad = False

    def forward(self,x,fea=None): # fea [1,14,128,160,160] x [14,3,80,80]
        T,C,H,W = x.shape
        l3 = 0.0
        if self.is_prompt:
            prompt = self.prompt_encoder(x).squeeze()
            if fea is not None:
                l3 = self.Distillation_loss(fea, prompt)
            prompt = prompt-prompt[0]
            prompt = self.layernorm(prompt)
            
            x = torch.cat([x,prompt],dim=1)
            x = self.conv1(x)
        else:
            prompt = x
        if self.is_adapter and self.model=="swin":
            adapter1 = self.adapter1(prompt)
            adapter2 = self.adapter2(adapter1)
            adapter3 = self.adapter3(adapter2)
            adapter4 = self.adapter4(adapter3)

            x = self.process_one_image(x,[self.flatten(adapter1).transpose(1,2),self.flatten(adapter2).transpose(1,2),self.flatten(adapter3).transpose(1,2),self.flatten(adapter4).transpose(1,2)]) # [B,1024,192] [B,256,384] [B,64,768] [B,64,768]
        else:
            x = self.process_one_image(x)

        # [1024,192] [256,384],[64,768],[64,768]
        fs = []
        if self.is_gate:
            # for f in x:
            #     fs.append(F.adaptive_avg_pool1d(f.view(14,-1),self.head_fea).view(14,-1))
            x = self.gate(prompt,x,T)
            
        else:
            # for f in x:
            #     fs.append(F.adaptive_avg_pool2d(f,(1,1)).view(T,-1))
            x = torch.concat(x,dim=1)
        # x = torch.cat([x,torch.abs(x-x[0])],dim=1)
        x = x-x[0]
        out = self.head(x)
        if self.data_type:
            return out.view(T)
        else:
            return out.view(T)[1:],l3
    
    def Distillation_loss(self,tea,stu): # [14,512,256,256] [14,4,256,256]
        B, C, H, W = tea.shape
        tea = self.conv_dist_0(tea)
        tea = self.avgpool(tea).view(B,self.dist_fea,self.dist_fea)
        # tea = self.fc_dist(tea.view(14,-1))
        tea_0 = tea[0].unsqueeze(0).repeat(B-1,1,1)
        tea_sim = torch.matmul(tea[1:], tea_0.transpose(-2, -1)).view(B-1,-1)
        tea_diff =(torch.abs(tea[1:]-tea[0])).view(B-1,-1)
        
        stu = self.conv_dist_1(stu)
        stu = self.avgpool(stu).view(B,self.dist_fea,self.dist_fea)
        stu_0 = stu[0].unsqueeze(0).repeat(B-1,1,1)
        stu_sim = torch.matmul(stu[1:], stu_0.transpose(-2, -1)).view(B-1,-1)
        stu_diff = (torch.abs(stu[1:]-stu[0])).view(B-1,-1)

        output_diff =KL_loss(stu_diff,tea_diff)
        output_sim = KL_loss(stu_sim,tea_sim)
        output =  (output_sim+output_diff)
        return output.item()
    
def KL_loss(p,q):
    # p stu,q tea
    # B,L
    T1 = 10
    T2 = 10
    p = torch.sigmoid(p/T1)
    q = torch.sigmoid(q/T2)
    p = torch.clamp(p, min=1e-7, max=1 - 1e-7)
    q = torch.clamp(q, min=1e-7, max=1 - 1e-7)
    kl_loss = q*(torch.log(q)-torch.log(p))+ (1-q)*(torch.log(1-q)-torch.log(1-p))
    return kl_loss.mean()
