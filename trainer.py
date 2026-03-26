import copy, json, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from models import BAMR2UNet, PatchDiscriminator, DnCNN, UNetBaseline
from losses import LegAnatomyPriorLoss, compute_gradient_penalty
from dataset import LegPhantomGenerator, EITForwardSolver, HTVReconstructor



def compute_ssim_numpy(p, t):
    mu_p, mu_t = p.mean(), t.mean()
    s_p, s_t   = p.std(), t.std()
    cov = np.mean((p - mu_p) * (t - mu_t))
    C1, C2 = 6.5025, 58.5225
    return float((2*mu_p*mu_t+C1)*(2*cov+C2) /
                 ((mu_p**2+mu_t**2+C1)*(s_p**2+s_t**2+C2)+1e-9))

def compute_psnr(p, t, max_val=2.0):
    mse = np.mean((p - t)**2)
    return 100.0 if mse < 1e-10 else float(10*np.log10(max_val**2/mse))

def evaluate_batch(pred_batch, target_batch):
    rmse_l, ssim_l, psnr_l = [], [], []
    for p, t in zip(pred_batch.cpu().numpy(), target_batch.cpu().numpy()):
        p, t = p.squeeze(), t.squeeze()
        rmse_l.append(np.sqrt(np.mean((p-t)**2)))
        ssim_l.append(compute_ssim_numpy(p, t))
        psnr_l.append(compute_psnr(p, t))
    return np.mean(rmse_l), np.mean(ssim_l), np.mean(psnr_l)



class MetricsTracker:
    def __init__(self):
        self.history = defaultdict(list)

    def update(self, **kwargs):
        for k, v in kwargs.items():
            self.history[k].append(float(v))

    def get_latest(self, key, n=1):
        vals = self.history.get(key, [])
        return np.mean(vals[-n:]) if vals else 0.0

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({k: [float(x) for x in v]
                       for k, v in self.history.items()}, f, indent=2)



class WGAN_BAM_R2UNet_Trainer:
    def __init__(self, cfg):
        self.cfg    = cfg
        self.device = torch.device(cfg['device'])
        self.out    = Path(cfg['output_dir'])
        self.out.mkdir(exist_ok=True)

        self.G = BAMR2UNet(base=cfg['base_ch'], t=cfg['recurrent_t']).to(self.device)
        self.D = PatchDiscriminator(in_ch=2, base=64).to(self.device)

        self.opt_G  = optim.Adam(self.G.parameters(), lr=cfg['lr_g'], betas=(0.5, 0.999))
        self.opt_D  = optim.Adam(self.D.parameters(), lr=cfg['lr_d'], betas=(0.5, 0.999))
        self.sched_G = CosineAnnealingLR(self.opt_G, cfg['epochs'], eta_min=1e-6)
        self.sched_D = CosineAnnealingLR(self.opt_D, cfg['epochs'], eta_min=1e-6)

        self.criterion = LegAnatomyPriorLoss(cfg['img_size'], cfg).to(self.device)
        self.tracker   = MetricsTracker()

    def train_epoch(self, loader):
        self.G.train(); self.D.train()
        d_l, g_l = [], []
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)

            # Train discriminator
            for _ in range(self.cfg['n_critic']):
                self.opt_D.zero_grad()
                fake   = self.G(x).detach()
                gp     = compute_gradient_penalty(self.D, y, fake, x, self.device)
                d_loss = self.D(x, fake).mean() - self.D(x, y).mean() \
                         + self.cfg['lambda_gp'] * gp
                d_loss.backward()
                self.opt_D.step()
                d_l.append(d_loss.item())

            # Train generator
            self.opt_G.zero_grad()
            fake      = self.G(x)
            g_adv     = -self.D(x, fake).mean()
            g_cont, _ = self.criterion(fake, y)
            g_loss    = g_adv + g_cont
            g_loss.backward()
            nn.utils.clip_grad_norm_(self.G.parameters(), 1.0)
            self.opt_G.step()
            g_l.append(g_loss.item())

        return np.mean(d_l), np.mean(g_l)

    @torch.no_grad()
    def validate(self, loader):
        self.G.eval()
        rmse_l, ssim_l, psnr_l = [], [], []
        for x, y in loader:
            r, s, p = evaluate_batch(self.G(x.to(self.device)), y.to(self.device))
            rmse_l.append(r); ssim_l.append(s); psnr_l.append(p)
        return np.mean(rmse_l), np.mean(ssim_l), np.mean(psnr_l)

    def fit(self, train_loader, val_loader):
        print(f'\n  BAM-R2UNet Training  device={self.cfg["device"]}'
              f'  epochs={self.cfg["epochs"]}  n_critic={self.cfg["n_critic"]}')
        print(f'  G params={sum(p.numel() for p in self.G.parameters() if p.requires_grad):,}'
              f'  D params={sum(p.numel() for p in self.D.parameters() if p.requires_grad):,}')

        # Estimate time per epoch
        n_batches = len(train_loader)
        print(f'  Batches per epoch={n_batches}  '
              f'Discriminator forward passes/epoch={n_batches*self.cfg["n_critic"]}')

        best_ssim, best_state = 0.0, None

        for epoch in range(1, self.cfg['epochs'] + 1):
            t0 = time.time()
            d_loss, g_loss = self.train_epoch(train_loader)
            self.sched_G.step(); self.sched_D.step()


            rmse, ssim_v, psnr = self.validate(val_loader)
            elapsed = time.time() - t0
            eta = elapsed * (self.cfg['epochs'] - epoch)

            self.tracker.update(
                d_loss=d_loss, g_loss=g_loss,
                val_rmse=rmse, val_ssim=ssim_v, val_psnr=psnr,
                lr_g=self.opt_G.param_groups[0]['lr']
            )
            print(f'  Ep {epoch:3d}/{self.cfg["epochs"]} '
                  f'D={d_loss:7.3f} G={g_loss:8.3f} '
                  f'RMSE={rmse:.4f} SSIM={ssim_v:.4f} PSNR={psnr:.1f}dB '
                  f'[{elapsed:.1f}s  ETA≈{eta:.0f}s]')

            if ssim_v > best_ssim:
                best_ssim  = ssim_v
                best_state = copy.deepcopy(self.G.state_dict())

            if epoch % self.cfg['save_interval'] == 0:
                torch.save(
                    {'epoch': epoch,
                     'G_state': self.G.state_dict(),
                     'D_state': self.D.state_dict()},
                    str(self.out / f'checkpoint_ep{epoch}.pth'))

        if best_state:
            self.G.load_state_dict(best_state)
            print(f'\n  Restored best model with SSIM={best_ssim:.4f}')

        self.tracker.save(str(self.out / 'training_history.json'))
        return self.tracker



@torch.no_grad()
def evaluate_all_methods(G, dncnn, unet, device, cfg, n_eval=None):
    # Reduce evaluation samples automatically for CPU mode
    if n_eval is None:
        n_eval = 20 if cfg['device'] == 'cpu' else 60

    conditions = ['Noise-free', 'SNR=30dB', 'SNR=45dB', 'SNR=55dB']
    snr_vals   = [None, 30, 45, 55]
    gen = LegPhantomGenerator(cfg['img_size'])
    fwd = EITForwardSolver(cfg['img_size'], cfg['n_electrodes'])
    htv = HTVReconstructor(cfg['img_size'], cfg['n_electrodes'])

    metrics = {m: {c: {'rmse': [], 'ssim': [], 'psnr': []} for c in conditions}
               for m in ['HTV', 'DnCNN', 'U-Net', 'BAM-R2UNet']}

    G.eval()
    if dncnn: dncnn.eval()
    if unet:  unet.eval()

    for snr_db, cond in zip(snr_vals, conditions):
        print(f'    Evaluating: {cond} ({n_eval} samples)...')
        for _ in range(n_eval):
            sigma, _  = gen.generate()
            htv_img   = htv.reconstruct(fwd.solve(sigma, snr_db=snr_db))
            true_t    = torch.tensor(sigma[None, None]).to(device)
            htv_t     = torch.tensor(htv_img[None, None]).to(device)

            for key, pred_t in [
                ('HTV',        htv_t),
                ('BAM-R2UNet', G(htv_t)),
                ('DnCNN',      dncnn(htv_t) if dncnn else None),
                ('U-Net',      unet(htv_t)  if unet  else None),
            ]:
                if pred_t is None:
                    continue
                r, s, p = evaluate_batch(pred_t, true_t)
                metrics[key][cond]['rmse'].append(r)
                metrics[key][cond]['ssim'].append(s)
                metrics[key][cond]['psnr'].append(p)

    for method in metrics:
        for cond in conditions:
            for k in ['rmse', 'ssim', 'psnr']:
                v = metrics[method][cond][k]
                metrics[method][cond][k] = float(np.mean(v)) if v else 0.0
    return metrics


def run_ablation_study(train_loader, val_loader, device, cfg, n_quick=None):
    # Automatically shorten quick training epochs for CPU mode
    if n_quick is None:
        n_quick = max(3, cfg['epochs'] // 4)

    gen = LegPhantomGenerator(cfg['img_size'])
    fwd = EITForwardSolver(cfg['img_size'], cfg['n_electrodes'])
    htv_rec = HTVReconstructor(cfg['img_size'], cfg['n_electrodes'])

    variants = {
        'HTV (No post-processing)':    None,
        'U-Net (Baseline)':      UNetBaseline(base=cfg['base_ch']).to(device),
        'DnCNN':             DnCNN().to(device),
        'BAM-R2UNet (Full)': BAMR2UNet(
            base=cfg['base_ch'], t=cfg['recurrent_t']).to(device),
    }
    results = {}

    for name, model in variants.items():
        print(f'    Ablation: {name}  (quick training {n_quick} epochs)')

        if model is None:
            n_htv = min(30, cfg['n_samples'] // 10)
            rl, sl, pl = [], [], []
            for _ in range(n_htv):
                sigma, _ = gen.generate()
                h = htv_rec.reconstruct(fwd.solve(sigma, snr_db=45))
                rl.append(np.sqrt(np.mean((h - sigma)**2)))
                sl.append(compute_ssim_numpy(h, sigma))
                pl.append(compute_psnr(h, sigma))
            results[name] = {
                'rmse': float(np.mean(rl)),
                'ssim': float(np.mean(sl)),
                'psnr': float(np.mean(pl)),
            }
            continue

        loss_fn = LegAnatomyPriorLoss(cfg['img_size'], cfg).to(device)
        opt = optim.Adam(model.parameters(), lr=cfg['lr_g'])
        model.train()
        for ep in range(n_quick):
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                pred = model(xb)
                loss, _ = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        model.eval()
        rl, sl, pl = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                r, s, p = evaluate_batch(model(xb.to(device)), yb.to(device))
                rl.append(r); sl.append(s); pl.append(p)
        results[name] = {
            'rmse': float(np.mean(rl)),
            'ssim': float(np.mean(sl)),
            'psnr': float(np.mean(pl)),
        }
    return results


def compute_snr_robustness(models_dict, device, cfg, snr_range=None, n_per=None):
    if snr_range is None:
        snr_range = [15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    if n_per is None:
        n_per = 10 if cfg['device'] == 'cpu' else 20

    gen = LegPhantomGenerator(cfg['img_size'])
    fwd = EITForwardSolver(cfg['img_size'], cfg['n_electrodes'])
    htv_rec = HTVReconstructor(cfg['img_size'], cfg['n_electrodes'])

    results = {name: {'snr': snr_range, 'rmse': [], 'ssim': [], 'psnr': []}
               for name in models_dict}

    for snr in snr_range:
        tl, hl = [], []
        for _ in range(n_per):
            sigma, _ = gen.generate()
            tl.append(sigma)
            hl.append(htv_rec.reconstruct(fwd.solve(sigma, snr_db=snr)))

        true_t = torch.tensor(np.array(tl)[:, None]).to(device)
        htv_t  = torch.tensor(np.array(hl)[:, None]).to(device)

        for name, model in models_dict.items():
            if model is None:
                pred_t = htv_t
            else:
                model.eval()
                with torch.no_grad():
                    pred_t = model(htv_t)
            r, s, p = evaluate_batch(pred_t, true_t)
            results[name]['rmse'].append(r)
            results[name]['ssim'].append(s)
            results[name]['psnr'].append(p)

    return results