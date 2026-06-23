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

class ResidualBlock(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim, n_groups = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels= out_channel, kernel_size= (3, 3), padding=(1,1))
        self.conv2 = nn.Conv2d(in_channels= out_channel, out_channels= out_channel, kernel_size= (3, 3), padding=(1,1))
        self.norm1 = nn.GroupNorm(n_groups, in_channel)
        self.norm2 = nn.GroupNorm(n_groups, out_channel)
        self.act = nn.ReLU()
        self.linear = nn.Linear(emb_dim ,out_channel)
        self.residual_conv = nn.Conv2d(in_channels = in_channel, out_channels= out_channel, kernel_size= (1,1)) if in_channel!= out_channel else nn.Identity()
    
    def forward(self, x, t_embd):
        residual = self.residual_conv(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.act(x)
        t_embd = self.linear(t_embd)
        x = self.conv2(x) + t_embd[:, :, None, None]
        x = x + residual
        return x

class DownConv(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim):
        super().__init__()
        self.max_pooling = nn.MaxPool2d(kernel_size= (2,2), stride= (2,2))
        self.residualblock = ResidualBlock(in_channel, out_channel, emb_dim)
        
    
    def forward(self, x, t_emb):
        x = self.max_pooling(x)
        x = self.residualblock(x, t_emb)
        return x

class UpConv(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim):
        super().__init__()
        self.up_conv = nn.ConvTranspose2d(in_channels= in_channel, out_channels= out_channel, kernel_size= (2,2), stride= (2,2))
        self.residualblock = ResidualBlock(in_channel, out_channel, emb_dim)
    def forward(self, x, x_skip, t_emb):
        x = self.up_conv(x)
        x_skip = F.interpolate(x_skip, x.shape[2::])
        x_stack = torch.cat((x_skip, x), dim = 1)
        x_stack = self.residualblock(x_stack, t_emb)
        return x_stack

class ResUnet_TimeEmbedding(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim):
        super().__init__()
        self.time_embedding = TimeEmbedding(emb_dim)

        self.doublconv = ResidualBlock(in_channel, 64, emb_dim, n_groups= 1)

        self.downconv1 = DownConv(64 , 128, emb_dim)
        self.downconv2 = DownConv(128 , 256, emb_dim)
        self.bottleneck = DownConv(256, 512, emb_dim)

        self.upconv1 = UpConv(512, 256, emb_dim)
        self.upconv2 = UpConv(256, 128, emb_dim)
        self.upconv3 = UpConv(128, 64, emb_dim)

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
        x5 = self.bottleneck(x3, t_emb)
        #print(x5.shape)
        x6 = self.upconv1(x5, x3, t_emb)
        #print(x6.shape)
        x7 = self.upconv2(x6, x2, t_emb)
        #print(x7.shape)
        x8 = self.upconv3(x7, x1, t_emb)
        #print(x8.shape)
        x9 = self.conv(x8)  
        #print(x9.shape)
        return x9
