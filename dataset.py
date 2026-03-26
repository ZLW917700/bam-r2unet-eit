import math, random, time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.utils.data import Dataset


LEG_TISSUE = {
    'skin':             0.00043,
    'subcutaneous_fat': 0.040,
    'deep_fat':         0.035,
    'muscle_longit':    0.500,
    'muscle_transv':    0.080,
    'compact_bone':     0.020,
    'cancellous_bone':  0.070,
    'blood_vessel':     0.700,
    'nerve':            0.030,
    'lymph':            0.500,
    'edema':            0.800,
    'tumor':            0.300,
    'hematoma':         0.150,
}


class LegPhantomGenerator:
    """Leg phantom generator for EIT simulation"""

    def __init__(self, size=64):
        self.size = size
        self.cx = size // 2
        self.cy = size // 2
        self.R  = size // 2 - 4
        Y, X = np.ogrid[:size, :size]
        self.Y    = Y.astype(np.float32)
        self.X    = X.astype(np.float32)
        self.dist = np.sqrt((self.X - self.cx)**2 + (self.Y - self.cy)**2)

    def _ellipse_mask(self, cx, cy, rx, ry, angle_deg=0):
        theta = np.deg2rad(angle_deg)
        dx = self.X - cx;  dy = self.Y - cy
        xr = dx*np.cos(theta) + dy*np.sin(theta)
        yr = -dx*np.sin(theta) + dy*np.cos(theta)
        return (xr**2/rx**2 + yr**2/ry**2) <= 1

    def _circle_mask(self, cx, cy, r):
        return (self.X-cx)**2 + (self.Y-cy)**2 <= r**2

    def generate(self, n_anomaly=None, anomaly_types=None,
                 shape_noise=0.03, conductivity_noise=0.05):
        """
        Returns:
            sigma: float32 H×W conductivity map
            label_map: int32 H×W tissue segmentation map
        """
        size = self.size
        sigma     = np.zeros((size, size), dtype=np.float32)
        label_map = np.zeros((size, size), dtype=np.int32)
        cx, cy, R = self.cx, self.cy, self.R

        leg_rx = R*(1+np.random.uniform(-shape_noise, shape_noise))
        leg_ry = R*(1+np.random.uniform(-shape_noise*0.5, shape_noise*0.5))
        leg_angle = np.random.uniform(-5, 5)
        leg_mask  = self._ellipse_mask(cx, cy, leg_rx, leg_ry, leg_angle)

        # Skin layer
        sk = np.random.randint(1, 4)
        ski = self._ellipse_mask(cx, cy, leg_rx-sk, leg_ry-sk, leg_angle)
        skin_mask = leg_mask & ~ski
        sigma[skin_mask] = np.clip(LEG_TISSUE['skin']*1000*(1+np.random.uniform(-conductivity_noise, conductivity_noise)), 0.30, 0.60)
        label_map[skin_mask] = 1

        # Subcutaneous fat layer
        ft = np.random.randint(5, 11)
        fi = self._ellipse_mask(cx, cy, leg_rx-sk-ft, leg_ry-sk-ft*0.8, leg_angle)
        fat_mask = ski & ~fi
        sigma[fat_mask] = np.clip(LEG_TISSUE['subcutaneous_fat']*10*(1+np.random.uniform(-conductivity_noise, conductivity_noise)), 0.30, 0.55)
        label_map[fat_mask] = 2

        # Muscle
        sigma[fi] = np.clip(LEG_TISSUE['muscle_longit']*2*(1+np.random.uniform(-conductivity_noise, conductivity_noise)), 0.80, 1.20)
        label_map[fi] = 3

        # Tibia bone
        tcx = cx+np.random.randint(-6,-2);  tcy = cy+np.random.randint(-2,2)
        trx = np.random.uniform(6,9);       try_ = np.random.uniform(8,12)
        tm  = self._ellipse_mask(tcx,tcy,trx,try_) & fi
        ti  = self._ellipse_mask(tcx,tcy,trx-np.random.uniform(1.5,2.5),try_-np.random.uniform(1.5,2.5))
        sig_cb = np.clip(LEG_TISSUE['compact_bone']*5*(1+np.random.uniform(-conductivity_noise*0.5,conductivity_noise*0.5)),0.05,0.15)
        sig_sb = np.clip(LEG_TISSUE['cancellous_bone']*8*(1+np.random.uniform(-conductivity_noise*0.5,conductivity_noise*0.5)),0.10,0.25)
        sigma[tm & ~ti] = sig_cb;  label_map[tm & ~ti] = 4
        sigma[tm &  ti] = sig_sb;  label_map[tm &  ti] = 5

        # Fibula bone
        fcx = cx+np.random.randint(8,13);   fcy = cy+np.random.randint(-3,3)
        frx = np.random.uniform(3,5);       fry = np.random.uniform(4,7)
        fm  = self._ellipse_mask(fcx,fcy,frx,fry) & fi & ~tm
        sigma[fm] = np.clip(sig_cb*0.9, 0.05, 0.15);  label_map[fm] = 4

        # Blood vessels
        for vx,vy,vr,vs in [
            (cx-int(trx*1.2), cy-int(try_*0.7), np.random.randint(2,4), LEG_TISSUE['blood_vessel']*2),
            (cx+int(trx*0.5), cy+int(try_*0.8), np.random.randint(2,4), LEG_TISSUE['blood_vessel']*2),
            (cx-int((leg_rx-sk-ft)*0.6), cy-int((leg_ry-sk-ft*0.8)*0.3), np.random.randint(1,3), LEG_TISSUE['blood_vessel']*2),
        ]:
            vm = self._circle_mask(vx,vy,vr) & fi
            sigma[vm] = np.clip(vs*(1+np.random.uniform(-conductivity_noise,conductivity_noise)),1.20,1.60)
            label_map[vm] = 6

        # Nerve bundle
        nm = self._circle_mask(cx-int(trx*0.8), cy+int(try_*0.5), np.random.randint(1,3)) & fi & ~tm
        sigma[nm] = np.clip(LEG_TISSUE['nerve']*5, 0.08, 0.20);  label_map[nm] = 7

        # Random anomalies
        if n_anomaly is None:
            n_anomaly = np.random.choice([0,1,2,3], p=[0.25,0.35,0.25,0.15])
        if anomaly_types is None:
            anomaly_types = ['edema','tumor','hematoma','foreign']
        placed = 0
        for _ in range(n_anomaly*20):
            if placed >= n_anomaly: break
            atype = np.random.choice(anomaly_types)
            ax_ = np.random.randint(cx-int((leg_rx-sk-ft)*0.7), cx+int((leg_rx-sk-ft)*0.7))
            ay_ = np.random.randint(cy-int((leg_ry-sk-ft*0.8)*0.7), cy+int((leg_ry-sk-ft*0.8)*0.7))
            ar  = np.random.randint(3,9)
            if not fi[ay_, ax_]: continue
            if np.random.random() < 0.5:
                amask = self._circle_mask(ax_, ay_, ar)
            else:
                amask = self._ellipse_mask(ax_, ay_, ar*np.random.uniform(0.7,1.5),
                                           ar*np.random.uniform(0.7,1.5), np.random.uniform(0,180))
            amask &= fi & ~tm & ~fm
            val_map = {'edema': LEG_TISSUE['edema']*(1+np.random.uniform(-0.1,0.2)),
                       'tumor': LEG_TISSUE['tumor']*(1+np.random.uniform(-0.1,0.3)),
                       'hematoma': LEG_TISSUE['hematoma']*(1+np.random.uniform(-0.1,0.1)),
                       'foreign': np.random.uniform(0.1,1.8)}
            sigma[amask] = np.clip(val_map[atype], 0.05, 2.0)
            label_map[amask] = 8;  placed += 1

        sigma[~leg_mask] = 0.0
        return np.clip(sigma, 0.0, 2.0).astype(np.float32), label_map


class EITForwardSolver:
    """EIT forward problem solver (simplified sensitivity matrix method)"""
    def __init__(self, size=64, n_elec=16):
        self.size = size;  self.n_elec = n_elec
        self.cx = size//2; self.cy = size//2; self.R = size//2-4
        Y, X = np.mgrid[:size, :size]
        self.dist  = np.sqrt((X-self.cx)**2 + (Y-self.cy)**2).astype(np.float32)
        self.angle = np.arctan2(Y-self.cy, X-self.cx).astype(np.float32)
        self.mask  = self.dist <= self.R
        self._build_sensitivity()

    def _build_sensitivity(self):
        self.sensitivity_list = []
        for k in range(self.n_elec):
            t1 = 2*np.pi*k/self.n_elec
            for m in range(2, self.n_elec-1):
                t2 = 2*np.pi*((k+m) % self.n_elec)/self.n_elec
                w1 = np.exp(-((self.angle-t1)**2)/0.9)*self.mask
                w2 = np.exp(-((self.angle-t2)**2)/0.9)*self.mask
                s  = w1*w2/(self.dist+1.5)**2
                self.sensitivity_list.append((s/(s.sum()+1e-9)).astype(np.float32))
        self.sensitivity_list = self.sensitivity_list[:208]

    def solve(self, sigma, snr_db=None):
        vols = np.array([float(np.sum(sigma*s)) for s in self.sensitivity_list], dtype=np.float32)
        if snr_db is not None:
            pwr = float(np.mean(vols**2))
            if pwr > 0:
                vols += np.random.randn(len(vols)).astype(np.float32)*math.sqrt(pwr/10**(snr_db/10))
        return vols


class HTVReconstructor:
    """HTV pre-reconstruction (linear back projection + TV regularization)"""
    def __init__(self, size=64, n_elec=16):
        self.size = size;  self.n_elec = n_elec
        self.cx = size//2; self.cy = size//2; self.R = size//2-4
        Y, X = np.mgrid[:size, :size]
        self.dist  = np.sqrt((X-self.cx)**2 + (Y-self.cy)**2).astype(np.float32)
        self.angle = np.arctan2(Y-self.cy, X-self.cx).astype(np.float32)
        self.mask  = self.dist <= self.R

    def _tv_regularize(self, img, weight=0.08, n_iter=20):
        u = img.copy().astype(np.float64)
        px, py = np.zeros_like(u), np.zeros_like(u)
        tau = 0.25
        for _ in range(n_iter):
            gx = np.roll(u,-1,1)-u;  gy = np.roll(u,-1,0)-u
            px_n = px+tau*gx;        py_n = py+tau*gy
            norm = np.maximum(1.0, np.sqrt(px_n**2+py_n**2)/weight)
            px, py = px_n/norm, py_n/norm
            u = img - weight*(px-np.roll(px,1,1) + py-np.roll(py,1,0))
        return u.astype(np.float32)

    def reconstruct(self, voltages, n_iter=3, blur_sigma=2.5):
        out = np.zeros((self.size, self.size), dtype=np.float32)
        for i, v in enumerate(voltages):
            theta = 2*np.pi*i/len(voltages)
            w = np.exp(-((self.angle-theta)**2)/0.7)*self.mask
            out += float(v)*w
        out = (out-out.min())/(out.max()-out.min()+1e-9)*2.0
        out = gaussian_filter(out, sigma=blur_sigma)
        for _ in range(n_iter):
            out = self._tv_regularize(out, weight=0.06)
        out += np.random.randn(*out.shape).astype(np.float32)*0.03
        out[~self.mask] = 0.0
        return np.clip(out, 0, 2.0)


def build_dataset_files(cfg):
    """Generate and save complete simulation dataset to cfg['output_dir']/dataset/"""
    out_dir = Path(cfg['output_dir'])/'dataset'
    out_dir.mkdir(parents=True, exist_ok=True)
    n, sz = cfg['n_samples'], cfg['img_size']
    gen = LegPhantomGenerator(sz)
    fwd = EITForwardSolver(sz, cfg['n_electrodes'])
    htv = HTVReconstructor(sz, cfg['n_electrodes'])
    inputs_all  = np.zeros((n,1,sz,sz), dtype=np.float32)
    targets_all = np.zeros((n,1,sz,sz), dtype=np.float32)
    labels_all  = np.zeros((n,sz,sz),   dtype=np.int32)
    snr_all     = np.zeros(n,           dtype=np.float32)
    snr_schedule = [None,30,45,55,None,45,55,30]
    print(f'  Generating {n} simulation samples (img={sz}×{sz})...')
    t0 = time.time()
    for i in range(n):
        sigma, lmap = gen.generate()
        snr_db = snr_schedule[i % len(snr_schedule)]
        vols   = fwd.solve(sigma, snr_db=snr_db)
        sp     = htv.reconstruct(vols)
        inputs_all[i,0]  = sp
        targets_all[i,0] = sigma
        labels_all[i]    = lmap
        snr_all[i]       = snr_db if snr_db is not None else -1.0
        if (i+1) % 400 == 0:
            e = time.time()-t0
            print(f'    [{i+1}/{n}]  {e:.1f}s  ETA={e/(i+1)*(n-i-1):.1f}s')
    np.save(str(out_dir/'inputs.npy'),  inputs_all)
    np.save(str(out_dir/'targets.npy'), targets_all)
    np.save(str(out_dir/'labels.npy'),  labels_all)
    np.save(str(out_dir/'snr.npy'),     snr_all)
    print(f'  Dataset saved to {out_dir} ({time.time()-t0:.1f}s)')
    return inputs_all, targets_all, labels_all, snr_all


class LegEITDataset(Dataset):
    """Leg EIT PyTorch Dataset"""
    def __init__(self, inputs, targets, augment=False):
        self.inputs  = torch.from_numpy(inputs)
        self.targets = torch.from_numpy(targets)
        self.augment = augment

    def __len__(self): return len(self.inputs)

    def __getitem__(self, idx):
        x = self.inputs[idx].clone()
        y = self.targets[idx].clone()
        if self.augment:
            k = random.randint(0,3)
            x = torch.rot90(x, k, dims=[1,2])
            y = torch.rot90(y, k, dims=[1,2])
            if random.random() > 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[2])
            if random.random() > 0.7:
                x = torch.clamp(x + torch.randn_like(x)*0.01, 0, 2.0)
        return x, y