import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryAttentionModule(nn.Module):
    """Boundary Attention Module (BAM): spatial branch + channel branch + learnable Laplacian enhancement"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels//reduction, 8)
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 1, bias=False), nn.Sigmoid(),
        )
        self.channel_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, channels), nn.Sigmoid(),
        )
        self.boundary_conv = nn.Conv2d(channels, channels, 3, padding=1,
                                        groups=channels, bias=False)
        with torch.no_grad():
            lap = torch.zeros(1,1,3,3)
            lap[0,0] = torch.tensor([[0.,-1.,0.],[-1.,4.,-1.],[0.,-1.,0.]])
            self.boundary_conv.weight.data.copy_(lap.expand(channels,1,3,3))
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta  = nn.Parameter(torch.tensor(0.3))
        self.gamma = nn.Parameter(torch.tensor(0.2))
        self.norm  = nn.BatchNorm2d(channels)

    def forward(self, x):
        sa   = self.spatial_branch(x)
        ca   = self.channel_branch(x).view(x.size(0), x.size(1), 1, 1)
        edge = torch.abs(self.boundary_conv(x))
        ew   = torch.sigmoid(edge - edge.mean(dim=[2,3], keepdim=True))
        out  = self.alpha*x*(1+sa)*ca + self.beta*x + self.gamma*ew*x
        return self.norm(out)


class RecurrentBlockBAM(nn.Module):
    """Recurrent residual convolution block with embedded BAM"""
    def __init__(self, channels, t=2, dropout=0.0):
        super().__init__()
        self.t = t
        def _conv(c): return nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c), nn.LeakyReLU(0.2, inplace=True))
        self.conv  = _conv(channels)
        self.conv2 = _conv(channels)
        self.bam   = BoundaryAttentionModule(channels)
        self.res   = nn.Conv2d(channels, channels, 1, bias=False)
        self.drop  = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        res = self.res(x)
        out = self.conv(x)
        for _ in range(self.t-1):
            out = self.conv(out+x)
        out = self.bam(self.conv2(out))
        return F.leaky_relu(self.drop(out)+res, 0.2, inplace=True)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t=2):
        super().__init__()
        self.proj   = nn.Sequential(nn.Conv2d(in_ch,out_ch,1,bias=False), nn.BatchNorm2d(out_ch))
        self.block1 = RecurrentBlockBAM(out_ch, t)
        self.block2 = RecurrentBlockBAM(out_ch, t)
        self.pool   = nn.MaxPool2d(2,2)
    def forward(self, x):
        x    = self.block2(self.block1(self.proj(x)))
        return self.pool(x), x


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, t=2):
        super().__init__()
        self.up     = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.proj   = nn.Sequential(nn.Conv2d(out_ch+skip_ch,out_ch,1,bias=False), nn.BatchNorm2d(out_ch))
        self.block1 = RecurrentBlockBAM(out_ch, t)
        self.block2 = RecurrentBlockBAM(out_ch, t)
    def forward(self, x, skip):
        x = self.proj(torch.cat([self.up(x), skip], dim=1))
        return self.block2(self.block1(x))


class BAMR2UNet(nn.Module):
    """
    BAM-R2UNet: Recurrent Residual U-Net with Boundary Attention
    Input [0,2] -> Output [0,2] (conductivity image)
    """
    def __init__(self, in_ch=1, out_ch=1, base=32, t=2):
        super().__init__()
        b = base
        self.enc1 = DownBlock(in_ch, b,    t)
        self.enc2 = DownBlock(b,    b*2,   t)
        self.enc3 = DownBlock(b*2,  b*4,   t)
        self.enc4 = DownBlock(b*4,  b*8,   t)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(b*8, b*16, 1, bias=False), nn.BatchNorm2d(b*16),
            RecurrentBlockBAM(b*16, t), RecurrentBlockBAM(b*16, t),
            nn.Dropout2d(0.1),
        )
        self.dec4 = UpBlock(b*16, b*8, b*8,  t)
        self.dec3 = UpBlock(b*8,  b*4, b*4,  t)
        self.dec2 = UpBlock(b*4,  b*2, b*2,  t)
        self.dec1 = UpBlock(b*2,  b,   b,    t)
        self.out_conv = nn.Sequential(
            nn.Conv2d(b, b//2, 3, padding=1, bias=False),
            nn.BatchNorm2d(b//2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(b//2, out_ch, 1), nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None: nn.init.ones_(m.weight)
                if m.bias  is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        x1, s1 = self.enc1(x)
        x2, s2 = self.enc2(x1)
        x3, s3 = self.enc3(x2)
        x4, s4 = self.enc4(x3)
        b  = self.bottleneck(x4)
        d4 = self.dec4(b,  s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return self.out_conv(d1) * 2.0


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator (70×70 receptive field)"""
    def __init__(self, in_ch=2, base=64):
        super().__init__()
        def cb(ic, oc, stride, norm=True):
            l = [nn.Conv2d(ic, oc, 4, stride=stride, padding=1, bias=not norm)]
            if norm: l.append(nn.InstanceNorm2d(oc))
            l.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*l)
        self.net = nn.Sequential(
            cb(in_ch,   base,   2, False),
            cb(base,    base*2, 2),
            cb(base*2,  base*4, 2),
            cb(base*4,  base*8, 1),
            nn.Conv2d(base*8, 1, 4, stride=1, padding=1),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, x, y):
        return self.net(torch.cat([x, y], dim=1))


class DnCNN(nn.Module):
    """Baseline: Deep Denoising Convolutional Neural Network (residual learning)"""
    def __init__(self, in_ch=1, out_ch=1, depth=17, base=64):
        super().__init__()
        l = [nn.Conv2d(in_ch, base, 3, padding=1, bias=True), nn.ReLU(inplace=True)]
        for _ in range(depth-2):
            l += [nn.Conv2d(base, base, 3, padding=1, bias=False), nn.BatchNorm2d(base), nn.ReLU(inplace=True)]
        l.append(nn.Conv2d(base, out_ch, 3, padding=1, bias=True))
        self.net = nn.Sequential(*l)
    def forward(self, x):
        return torch.clamp(x - self.net(x), 0, 2.0)


class UNetBaseline(nn.Module):
    """Ablation baseline: Standard U-Net (no BAM, no recurrent module)"""
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        def dc(ic, oc):
            return nn.Sequential(
                nn.Conv2d(ic,oc,3,padding=1,bias=False), nn.BatchNorm2d(oc), nn.ReLU(inplace=True),
                nn.Conv2d(oc,oc,3,padding=1,bias=False), nn.BatchNorm2d(oc), nn.ReLU(inplace=True))
        b = base
        self.e1=dc(in_ch,b); self.p1=nn.MaxPool2d(2)
        self.e2=dc(b,b*2);   self.p2=nn.MaxPool2d(2)
        self.e3=dc(b*2,b*4); self.p3=nn.MaxPool2d(2)
        self.e4=dc(b*4,b*8); self.p4=nn.MaxPool2d(2)
        self.bn=dc(b*8,b*16)
        self.u4=nn.ConvTranspose2d(b*16,b*8,2,2);  self.d4=dc(b*16,b*8)
        self.u3=nn.ConvTranspose2d(b*8,b*4,2,2);   self.d3=dc(b*8,b*4)
        self.u2=nn.ConvTranspose2d(b*4,b*2,2,2);   self.d2=dc(b*4,b*2)
        self.u1=nn.ConvTranspose2d(b*2,b,2,2);     self.d1=dc(b*2,b)
        self.out=nn.Sequential(nn.Conv2d(b,out_ch,1), nn.Sigmoid())
    def forward(self, x):
        e1=self.e1(x); e2=self.e2(self.p1(e1))
        e3=self.e3(self.p2(e2)); e4=self.e4(self.p3(e3))
        b=self.bn(self.p4(e4))
        d=self.d4(torch.cat([self.u4(b),e4],1))
        d=self.d3(torch.cat([self.u3(d),e3],1))
        d=self.d2(torch.cat([self.u2(d),e2],1))
        d=self.d1(torch.cat([self.u1(d),e1],1))
        return self.out(d)*2.0