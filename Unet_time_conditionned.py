import torch
from torch import nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim
        self.linear = nn.Linear(self.emb_dim, self.emb_dim)
        self.silu = nn.SiLU()
    
    def forward(self, t):
        i = torch.arange(0, self.emb_dim//2).to(device=t.device)
        sin_pos = torch.sin(t/10000**(2*i/self.emb_dim))
        cos_pos = torch.cos(t/10000**(2*i/self.emb_dim))
        time_emb = torch.stack((sin_pos, cos_pos), dim = -1)
        time_emb = torch.flatten(time_emb, start_dim=1)
        time_emb = self.linear(time_emb)
        time_emb = self.silu(time_emb)
        return time_emb

class ConvBlock(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim, n_groups = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels= out_channel, kernel_size= (3, 3), padding=(1,1))
        self.bn1 = nn.GroupNorm(n_groups, out_channel)
        self.conv2 = nn.Conv2d(in_channels= out_channel, out_channels= out_channel, kernel_size= (3, 3), padding=(1,1))
        self.bn2 = nn.GroupNorm(n_groups, out_channel)
        self.relu = nn.ReLU()
        self.linear = nn.Linear(emb_dim ,out_channel)
    
    def forward(self, x, t_embd):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        t_embd = self.linear(t_embd)
        x = self.conv2(x) + t_embd[:, :, None, None]
        x = self.bn2(x)
        x = self.relu(x)
        return x

class DownConv(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim):
        super().__init__()
        self.max_pooling = nn.MaxPool2d(kernel_size= (2,2), stride= (2,2))
        self.convblock = ConvBlock(in_channel, out_channel, emb_dim)
        
    
    def forward(self, x, t_emb):
        x = self.max_pooling(x)
        x = self.convblock(x, t_emb)
        return x

class UpConv(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim):
        super().__init__()
        self.up_conv = nn.ConvTranspose2d(in_channels= in_channel, out_channels= out_channel, kernel_size= (2,2), stride= (2,2))
        self.convblock = ConvBlock(in_channel, out_channel, emb_dim)
    def forward(self, x, x_skip, t_emb):
        x = self.up_conv(x)
        x_skip = F.interpolate(x_skip, x.shape[2::])
        x_stack = torch.cat((x_skip, x), dim = 1)
        x_stack = self.convblock(x_stack, t_emb)
        return x_stack

class Unet_TimeEmbedding(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim):
        super().__init__()
        self.time_embedding = TimeEmbedding(emb_dim)

        self.doublconv = ConvBlock(in_channel, 64, emb_dim)
        self.downconv1 = DownConv(64 , 128, emb_dim)
        self.downconv2 = DownConv(128 , 256, emb_dim)
        self.downconv3 = DownConv(256 , 512, emb_dim)
    
        self.bottleneck = DownConv(512, 1024, emb_dim)

        self.upconv1 = UpConv(1024, 512, emb_dim)
        self.upconv2 = UpConv(512, 256, emb_dim)
        self.upconv3 = UpConv(256, 128, emb_dim)
        self.upconv4 = UpConv(128, 64, emb_dim)

        self.conv = nn.Conv2d(64, out_channel, kernel_size= (1,1))

    
    def forward(self, x, t):
        t_emb = self.time_embedding(t)
        #print(t_emb.shape)
        #print(x.shape)
        x1 = self.doublconv(x, t_emb)
        #print(x1.shape)
        x2 = self.downconv1(x1, t_emb)
        #print(x2.shape)
        x3 = self.downconv2(x2, t_emb)
        #print(x3.shape)
        x4 = self.downconv3(x3, t_emb)
        #print(x4.shape)
        x5 = self.bottleneck(x4, t_emb)
        #print(x5.shape)
        x6 = self.upconv1(x5, x4, t_emb)
        #print(x6.shape)
        x7 = self.upconv2(x6, x3, t_emb)
        #print(x7.shape)
        x8 = self.upconv3(x7, x2, t_emb)
        #print(x8.shape)
        x9 = self.upconv4(x8, x1, t_emb)
        #print(x9.shape)  
        x10 = self.conv(x9)  
        #print(x10.shape)
        return x10



