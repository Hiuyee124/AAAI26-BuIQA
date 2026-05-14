import torch.nn as nn
import torchvision.models as models
import torch

def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=2, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if hasattr(m, 'bn3') and isinstance(m, nn.Module):
                    nn.init.constant_(m.bn3.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def forward(self, x):
        fs = []
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        fs.append(self.avgpool(x)[:,:,0,0])
        
        x = self.layer2(x)
        fs.append(self.avgpool(x)[:,:,0,0])
        
        x = self.layer3(x)
        fs.append(self.avgpool(x)[:,:,0,0])
        
        x = self.layer4(x)
        fs.append(self.avgpool(x)[:,:,0,0])
        
        return fs

    def get_10x_lr_params(self):
        for m in self.named_modules():
            if 'fc' in m[0]:
                if isinstance(m[1], (nn.Conv2d, nn.BatchNorm2d, nn.BatchNorm1d, nn.Linear)):
                    for p in m[1].parameters():
                        if p.requires_grad:
                            yield p

    def get_1x_lr_params(self):
        for m in self.named_modules():
            if 'fc' not in m[0]:
                if isinstance(m[1], (nn.Conv2d, nn.BatchNorm2d, nn.BatchNorm1d, nn.Linear)):
                    for p in m[1].parameters():
                        if p.requires_grad:
                            yield p

def make_network():
    # 加载预训练的ResNet18模型
    resnet18 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    pretrained_dict = resnet18.state_dict()
    
    # 移除全连接层参数
    pre_dict = {k: v for k, v in pretrained_dict.items() if k[:2] != 'fc'}
    
    # 创建自定义ResNet18模型
    from torchvision.models.resnet import BasicBlock
    net = ResNet(BasicBlock, [2, 2, 2, 2])  # ResNet18的层配置
    
    # 加载预训练权重
    net_dict = net.state_dict()
    net_dict.update(pre_dict)
    net.load_state_dict(net_dict)
    
    return net

if __name__ == '__main__':
    img_size = 256
    model = make_network()
    model.cuda()
    
    # 测试单张图像输入
    x1 = torch.randn((1, 3, img_size, img_size)).cuda()
    features = model(x1)
    
    # 打印各层特征尺寸
    for i, feat in enumerate(features):
        print(f"特征层 {i+1} 尺寸: {feat.shape}")