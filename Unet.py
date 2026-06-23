import torch
from torch import nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels= out_channel, kernel_size= (3, 3), padding=(1,1))
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(in_channels= out_channel, out_channels= out_channel, kernel_size= (3, 3), padding=(1,1))
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x

class DownConv(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.max_pooling = nn.MaxPool2d(kernel_size= (2,2), stride= (2,2))
        self.convblock = ConvBlock(in_channel, out_channel)
        
    
    def forward(self, x):
        x = self.max_pooling(x)
        x = self.convblock(x)
        return x

class UpConv(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.up_conv = nn.ConvTranspose2d(in_channels= in_channel, out_channels= out_channel, kernel_size= (2,2), stride= (2,2))
        self.convblock = ConvBlock(in_channel, out_channel)
    def forward(self, x, x_skip):
        x = self.up_conv(x)
        x_skip = F.interpolate(x_skip, x.shape[2::])
        x_stack = torch.cat((x_skip, x), dim = 1)
        x_stack = self.convblock(x_stack)
        return x_stack

class Unet(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.doublconv = ConvBlock(in_channel, 64)
        self.downconv1 = DownConv(64 , 128)
        self.downconv2 = DownConv(128 , 256)
        self.downconv3 = DownConv(256 , 512)
    
        self.bottleneck = DownConv(512, 1024)

        self.upconv1 = UpConv(1024, 512)
        self.upconv2 = UpConv(512, 256)
        self.upconv3 = UpConv(256, 128)
        self.upconv4 = UpConv(128, 64)

        self.conv = nn.Conv2d(64, out_channel, kernel_size= (1,1))

    
    def forward(self, x):
        #print(x.shape)
        x1 = self.doublconv(x)
        #print(x1.shape)
        x2 = self.downconv1(x1)
        #print(x2.shape)
        x3 = self.downconv2(x2)
        #print(x3.shape)
        x4 = self.downconv3(x3)
        #print(x4.shape)
        x5 = self.bottleneck(x4)
        #print(x5.shape)
        x6 = self.upconv1(x5, x4)
        #print(x6.shape)
        x7 = self.upconv2(x6, x3)
        #print(x7.shape)
        x8 = self.upconv3(x7, x2)
        #print(x8.shape)
        x9 = self.upconv4(x8, x1)
        #print(x9.shape)  
        x10 = self.conv(x9)  
        #print(x10.shape)
        return x10

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(device)

x = torch.randn((1, 1, 512 , 512))
x= x.to(device)

unet = Unet(1,1).to(device)


y = unet(x)
print(y.shape)
