import torch.nn as nn
import torchvision
from .transformer import TransformerEncoder
# from .BQA import Prompt

def Conv3x3BNReLU(in_channels,out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=3,stride=1,padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace=True)
        )

class VGG(nn.Module):
    def __init__(self, block_nums,num_classes=2):
        super(VGG, self).__init__()

        self.stage1 = self._make_layers(in_channels=3, out_channels=64, block_num=block_nums[0])
        self.stage2 = self._make_layers(in_channels=64, out_channels=128, block_num=block_nums[1])
        self.stage3 = self._make_layers(in_channels=128, out_channels=256, block_num=block_nums[2])
        self.stage4 = self._make_layers(in_channels=256, out_channels=512, block_num=block_nums[3])
        self.stage5 = self._make_layers(in_channels=512, out_channels=512, block_num=block_nums[4])
        self._init_params()

    def _make_layers(self, in_channels, out_channels, block_num):
        layers = []
        layers.append(Conv3x3BNReLU(in_channels,out_channels))
        for i in range(1,block_num):
            layers.append(Conv3x3BNReLU(out_channels,out_channels))
            layers.append(nn.MaxPool2d(kernel_size=2,stride=2, ceil_mode=False)) 
        return nn.Sequential(*layers)

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = x.view(x.size(0),-1)
        return x
    
class BQA(nn.Module): # 先经过单图像处理，然后要么先交叉注意力再混合，要么先分别混合再交叉注意力，最后加一个MLP
    def __init__(self,**kwargs):
        super(BQA,self).__init__()
        block_nums = [2, 2, 3, 3, 3]
        self.VGG=VGG(block_nums)
        self.conv0 = nn.Conv2d(in_channels=3,out_channels=3,kernel_size=3,stride=2,padding=1)
        self.classifier = nn.Sequential(
            nn.Linear(in_features=512,out_features=128),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=128, out_features=1)
            )
        # self.prompt = Prompt()
        self.apply(self._init_weights)
        

    # 初始化模型参数
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self,x):
        # x = self.conv0(x)
        x = self.VGG(x)
        out = self.classifier(x)
        return out[:,0]