import json, warnings
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

warnings.filterwarnings('ignore')

from config import CFG, set_seed
from dataset import (LegPhantomGenerator, EITForwardSolver,
                     HTVReconstructor, LegEITDataset, build_dataset_files)
from models import DnCNN, UNetBaseline
from losses import LegAnatomyPriorLoss
from trainer import (WGAN_BAM_R2UNet_Trainer, evaluate_batch, evaluate_all_methods,
                     run_ablation_study, compute_snr_robustness)
from visualizer import EITVisualizer


def main(cfg=None):
    if cfg is None: cfg = CFG
    device = torch.device(cfg['device'])
    vis    = EITVisualizer(cfg['output_dir'])
    set_seed(cfg['seed'])

    print('═'*65)
    print('  Leg EIT Post-Processing with Boundary Attention Mechanism')
    print('  BAM-R2UNet  -- Full Training and Evaluation Pipeline')
    print(f'  Device: {device}   Output: {cfg["output_dir"]}')
    print('═'*65)

    # ── Step 1: Dataset ────────────────────────────────────────────────────────
    print('\n[Step 1/6]  Simulation dataset...')
    ds_path  = Path(cfg['output_dir'])/'dataset'
    inp_file = ds_path/'inputs.npy'
    tgt_file = ds_path/'targets.npy'
    if inp_file.exists() and tgt_file.exists():
        print('  Loading existing dataset...')
        inputs_all  = np.load(str(inp_file))
        targets_all = np.load(str(tgt_file))
        # Truncate if existing dataset has more samples than needed
        if len(inputs_all) > cfg['n_samples']:
            inputs_all  = inputs_all[:cfg['n_samples']]
            targets_all = targets_all[:cfg['n_samples']]
        elif len(inputs_all) < cfg['n_samples']:
            inputs_all, targets_all, _, _ = build_dataset_files(cfg)
    else:
        inputs_all, targets_all, _, _ = build_dataset_files(cfg)

    N = len(inputs_all)
    n_tr  = int(N*cfg['train_ratio'])
    n_val = int(N*cfg['val_ratio'])
    idx = np.random.permutation(N)
    train_ds = LegEITDataset(inputs_all[idx[:n_tr]],             targets_all[idx[:n_tr]],             augment=True)
    val_ds   = LegEITDataset(inputs_all[idx[n_tr:n_tr+n_val]],   targets_all[idx[n_tr:n_tr+n_val]],   augment=False)
    test_ds  = LegEITDataset(inputs_all[idx[n_tr+n_val:]],       targets_all[idx[n_tr+n_val:]],       augment=False)
    train_loader = DataLoader(train_ds, cfg['batch_size'], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   cfg['batch_size'], shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  cfg['batch_size'], shuffle=False, num_workers=0)
    print(f'  Train={len(train_ds)}   Val={len(val_ds)}   Test={len(test_ds)}')

    # ── Step 2: Dataset Samples ─────────────────────────────────────────────────
    print('\n[Step 2/6]  Plotting dataset samples...')
    gen = LegPhantomGenerator(cfg['img_size'])
    vis.plot_dataset_samples(gen)

    # ── Step 3: Train BAM-R2UNet ───────────────────────────────────────────────
    print('\n[Step 3/6]  Training BAM-R2UNet (WGAN-GP)...')
    trainer = WGAN_BAM_R2UNet_Trainer(cfg)
    tracker = trainer.fit(train_loader, val_loader)
    G_model = trainer.G.eval()
    torch.save(G_model.state_dict(), str(Path(cfg['output_dir'])/'bam_r2unet_best.pth'))
    vis.plot_training_curves(dict(tracker.history))

    # ── Step 4: Baseline Models ──────────────────────────────────────────────────────
    print('\n[Step 4/6]  Training baseline models...')
    dncnn_model = DnCNN().to(device)
    unet_model  = UNetBaseline(base=cfg['base_ch']).to(device)
    loss_fn     = LegAnatomyPriorLoss(cfg['img_size'], cfg).to(device)
    for name, model in [('DnCNN', dncnn_model), ('U-Net', unet_model)]:
        print(f'  Training {name}...')
        contrast_epochs = min(cfg['epochs'], 5) if cfg['device'] == 'cpu' else min(cfg['epochs'], 80)
        opt = optim.Adam(model.parameters(), lr=cfg['lr_g'])
        sch = StepLR(opt, step_size=30, gamma=0.5)
        for ep in range(contrast_epochs):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(); pred = model(xb)
                loss, _ = loss_fn(pred, yb); loss.backward()
                import torch.nn as nn
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sch.step()
            print_interval = 2 if cfg['device'] == 'cpu' else 20
            if (ep+1) % print_interval == 0:
                model.eval(); rl, sl = [], []
                with torch.no_grad():
                    for xb, yb in val_loader:
                        r, s, _ = evaluate_batch(model(xb.to(device)), yb.to(device))
                        rl.append(r); sl.append(s)
                print(f'    Ep {ep+1:3d} RMSE={np.mean(rl):.4f} SSIM={np.mean(sl):.4f}')

    # ── Step 5: Reconstruction Comparison ────────────────────────────────────────────────────
    print('\n[Step 5/6]  Generating reconstruction comparison...')
    fwd_s = EITForwardSolver(cfg['img_size'], cfg['n_electrodes'])
    htv_s = HTVReconstructor(cfg['img_size'], cfg['n_electrodes'])

    def _rows(snr_db, n=4):
        rows = {k:[] for k in ['model','htv','bam_r2unet','dncnn','unet']}
        for _ in range(n):
            sigma, _ = gen.generate()
            htv_img  = htv_s.reconstruct(fwd_s.solve(sigma, snr_db=snr_db))
            ht = torch.tensor(htv_img[None,None]).to(device)
            with torch.no_grad():
                bam = G_model(ht).squeeze().cpu().numpy()
                dn  = dncnn_model(ht).squeeze().cpu().numpy()
                un  = unet_model(ht).squeeze().cpu().numpy()
            rows['model'].append(sigma); rows['htv'].append(htv_img)
            rows['bam_r2unet'].append(bam); rows['dncnn'].append(dn); rows['unet'].append(un)
        return rows

    for snr_db, title, fname in [
        (None, 'Reconstruction Comparison (Noise-free)',     'noisefree.png'),
        (30,   'Reconstruction Comparison (SNR=30dB)',  'snr30dB.png'),
        (45,   'Reconstruction Comparison (SNR=45dB)', 'snr45dB.png'),
        (55,   'Reconstruction Comparison (SNR=55dB)', 'snr55dB.png'),
    ]:
        vis.plot_reconstruction_comparison(_rows(snr_db), title, fname, n_show=4)

    # BAM Visualization & Tissue Segmentation
    sigma, _ = gen.generate(n_anomaly=2)
    htv_img  = htv_s.reconstruct(fwd_s.solve(sigma, snr_db=45))
    ht = torch.tensor(htv_img[None,None]).to(device)
    with torch.no_grad(): bam_pred = G_model(ht).squeeze().cpu().numpy()
    vis.plot_bam_visualization(htv_img[None], sigma[None], bam_pred[None])

    sigma_v, lmap = gen.generate(n_anomaly=2)
    htv_v = htv_s.reconstruct(fwd_s.solve(sigma_v, snr_db=45))
    with torch.no_grad(): pred_v = G_model(torch.tensor(htv_v[None,None]).to(device)).squeeze().cpu().numpy()
    vis.plot_tissue_segmentation(sigma_v[None], pred_v[None], lmap)

    # ── Step 6: System Evaluation ──────────────────────────────────────────────────────
    print('\n[Step 6/6]  System evaluation...')
    n_eval = 10 if cfg['device'] == 'cpu' else 60
    all_metrics = evaluate_all_methods(G_model, dncnn_model, unet_model, device, cfg, n_eval=n_eval)
    vis.plot_metrics_summary(all_metrics)

    conditions = ['Noise-free','SNR=30dB','SNR=45dB','SNR=55dB']
    print(f'\n  {"Method":<16} {"Condition":<12} {"RMSE":>8} {"SSIM":>8} {"PSNR":>8}')
    print('  '+'─'*56)
    for m in ['HTV','DnCNN','U-Net','BAM-R2UNet']:
        if m not in all_metrics: continue
        for c in conditions:
            r,s,p = all_metrics[m][c]['rmse'],all_metrics[m][c]['ssim'],all_metrics[m][c]['psnr']
            print(f'  {m:<16} {c:<12} {r:>8.4f} {s:>8.4f} {p:>8.2f}')
        print()

    n_quick = 3 if cfg['device'] == 'cpu' else 25
    ablation   = run_ablation_study(train_loader, val_loader, device, cfg, n_quick=n_quick)
    vis.plot_ablation(ablation)

    models_rob = {'HTV': None, 'DnCNN': dncnn_model, 'U-Net': unet_model, 'BAM-R2UNet': G_model}
    n_rob = 5 if cfg['device'] == 'cpu' else 20
    snr_range_cpu = [20, 30, 40, 50, 60] if cfg['device'] == 'cpu' else None
    robustness = compute_snr_robustness(models_rob, device, cfg, snr_range=snr_range_cpu, n_per=n_rob)
    vis.plot_snr_robustness(robustness)

    results = {'metrics': all_metrics, 'ablation': ablation,
               'robustness': {k:{kk:[float(x) for x in vv] for kk,vv in v.items()}
                              for k,v in robustness.items()}}
    with open(str(Path(cfg['output_dir'])/'results_summary.json'),'w',encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print('\n'+'═'*65)
    print('  All Done! Output files:')
    for p in sorted(Path(cfg['output_dir']).iterdir()):
        if p.suffix in ['.png','.pth','.json']: print(f'    {p}')
    print('═'*65)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',     type=int,   default=CFG['epochs'])
    parser.add_argument('--batch_size', type=int,   default=CFG['batch_size'])
    parser.add_argument('--n_samples',  type=int,   default=CFG['n_samples'])
    parser.add_argument('--base_ch',    type=int,   default=CFG['base_ch'])
    parser.add_argument('--lr_g',       type=float, default=CFG['lr_g'])
    parser.add_argument('--lr_d',       type=float, default=CFG['lr_d'])
    parser.add_argument('--device',     type=str,   default=CFG['device'])
    parser.add_argument('--seed',       type=int,   default=CFG['seed'])
    args = parser.parse_args()
    for k,v in vars(args).items(): CFG[k] = v
    set_seed(CFG['seed'])
    main(CFG)