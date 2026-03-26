import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, sigma=1.5, channel=1):
        super().__init__()
        self.ws = window_size; self.C1 = 0.01**2; self.C2 = 0.03**2
        self.ch = channel
        coords = torch.arange(window_size).float() - window_size//2
        g = torch.exp(-(coords**2)/(2*sigma**2)); g /= g.sum()
        k = g.outer(g).unsqueeze(0).unsqueeze(0)
        self.register_buffer('kernel', k.expand(channel,1,window_size,window_size))

    def forward(self, pred, target):
        p = self.ws//2; ch = self.ch
        mu1 = F.conv2d(pred,   self.kernel, padding=p, groups=ch)
        mu2 = F.conv2d(target, self.kernel, padding=p, groups=ch)
        m1, m2, m12 = mu1**2, mu2**2, mu1*mu2
        s1  = F.conv2d(pred**2,    self.kernel, padding=p, groups=ch) - m1
        s2  = F.conv2d(target**2,  self.kernel, padding=p, groups=ch) - m2
        s12 = F.conv2d(pred*target, self.kernel, padding=p, groups=ch) - m12
        ssim = ((2*m12+self.C1)*(2*s12+self.C2)) / \
               ((m1+m2+self.C1)*(s1+s2+self.C2)+1e-9)
        return 1.0 - ssim.mean()


class LegAnatomyPriorLoss(nn.Module):
    """
    Leg anatomy prior constraint loss
    L = λ_pix*L_pixel + λ_edge*L_edge + λ_layer*L_layer
      + λ_tv*L_tv + λ_ssim*L_ssim + λ_hist*L_hist
    """
    def __init__(self, img_size=64, cfg=None):
        super().__init__()
        c = cfg or {}
        self.lam_pixel = c.get('lambda_pixel', 100.0)
        self.lam_edge  = c.get('lambda_edge',   30.0)
        self.lam_layer = c.get('lambda_layer',  20.0)
        self.lam_tv    = c.get('lambda_tv',      5.0)
        self.lam_ssim  = c.get('lambda_ssim',   10.0)
        self.lam_hist  = c.get('lambda_hist',    2.0)
        self.ssim_loss = SSIMLoss(channel=1)
        sx = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]]).view(1,1,3,3)
        sy = torch.tensor([[-1.,-2.,-1.],[0.,0.,0.],[1.,2.,1.]]).view(1,1,3,3)
        self.register_buffer('sobel_x', sx)
        self.register_buffer('sobel_y', sy)
        sz = img_size; cx = cy = sz//2; R = sz//2-4
        Y, X = torch.meshgrid(torch.arange(sz), torch.arange(sz), indexing='ij')
        d = torch.sqrt((X.float()-cx)**2 + (Y.float()-cy)**2)
        def _m(cond): return cond.float().unsqueeze(0).unsqueeze(0)
        self.register_buffer('skin_mask',   _m((d<=R) & (d>R-3)))
        self.register_buffer('fat_mask',    _m((d<=R-3) & (d>R-10)))
        self.register_buffer('muscle_mask', _m(d<=R-10))
        self.register_buffer('core_mask',   _m(d<=R*0.35))

    def _edge_map(self, x):
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return torch.sqrt(gx**2+gy**2+1e-8)

    def _layer_constraint(self, pred, target):
        loss = torch.tensor(0.0, device=pred.device)
        for msk in [self.skin_mask, self.fat_mask, self.muscle_mask, self.core_mask]:
            s = msk.sum()+1e-9
            loss += F.l1_loss((pred*msk).sum()/s, (target*msk).sum()/s)
        return loss

    def _histogram_loss(self, pred, target):
        p, _ = torch.sort(pred.view(-1))
        t, _ = torch.sort(target.view(-1))
        n = min(len(p), len(t))
        return F.l1_loss(p[:n], t[:n])

    def forward(self, pred, target):
        l_pix  = F.l1_loss(pred, target) + 0.5*F.mse_loss(pred, target)
        l_edge = F.l1_loss(self._edge_map(pred), self._edge_map(target))
        l_layer= self._layer_constraint(pred, target)
        l_tv   = F.l1_loss(pred[:,:,1:,:], pred[:,:,:-1,:]) + \
                 F.l1_loss(pred[:,:,:,1:], pred[:,:,:,:-1])
        l_ssim = self.ssim_loss(pred, target)
        l_hist = self._histogram_loss(pred, target)
        total  = (self.lam_pixel*l_pix + self.lam_edge*l_edge +
                  self.lam_layer*l_layer + self.lam_tv*l_tv +
                  self.lam_ssim*l_ssim + self.lam_hist*l_hist)
        return total, {'pixel': l_pix.item(), 'edge': l_edge.item(),
                       'layer': l_layer.item(), 'tv': l_tv.item(),
                       'ssim': l_ssim.item(), 'hist': l_hist.item()}


def compute_gradient_penalty(D, real, fake, cond, device):
    """WGAN-GP gradient penalty term"""
    alpha  = torch.rand(real.size(0),1,1,1, device=device)
    interp = (alpha*real + (1-alpha)*fake).requires_grad_(True)
    d_out  = D(cond, interp)
    grads  = torch.autograd.grad(d_out, interp, torch.ones_like(d_out),
                                  create_graph=True, retain_graph=True)[0]
    return ((grads.view(grads.size(0),-1).norm(2,dim=1)-1)**2).mean()