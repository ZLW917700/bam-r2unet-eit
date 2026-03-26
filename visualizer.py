import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy.ndimage import gaussian_filter

from config import EIT_CMAP


class EITVisualizer:
    def __init__(self, out_dir):
        self.out = Path(out_dir); self.out.mkdir(exist_ok=True)

    def _savefig(self, fig, name, dpi=150):
        p = str(self.out/name)
        fig.savefig(p, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig); print(f'  ✔ {p}'); return p

    def _imshow(self, ax, img, title='', vmin=0, vmax=2, cmap=EIT_CMAP, colorbar=False):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
        ax.set_title(title, fontsize=10, pad=3); ax.axis('off')
        if colorbar: plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Conductivity (S/m)')
        return im

    def plot_dataset_samples(self, gen, n_rows=2, n_cols=5):
        na_list = [0,0,1,1,2,2,3,3,1,2,0,3,1,2,0,1,2,3]
        imgs = [gen.generate(n_anomaly=na_list[i])[0] for i in range(n_rows*n_cols)]
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*2.2, n_rows*2.4))
        for idx, (ax, img) in enumerate(zip(axes.flat, imgs)):
            self._imshow(ax, img, f'Anomalies={na_list[idx % len(na_list)]}')
        cbar_ax = fig.add_axes([0.92,0.1,0.013,0.8])
        fig.colorbar(plt.cm.ScalarMappable(cmap=EIT_CMAP, norm=plt.Normalize(0,2)),
                     cax=cbar_ax, label='Conductivity (S/m)')
        plt.suptitle('Leg Cross-section Simulation Dataset Samples', fontsize=12, y=1.01)
        plt.tight_layout(rect=[0,0,0.92,1])
        return self._savefig(fig, 'dataset_samples.png')

    def plot_flowchart(self):
        fig, ax = plt.subplots(figsize=(14,4.5))
        ax.set_xlim(0,14); ax.set_ylim(0,4.5); ax.axis('off')
        bw, bh = 1.6, 1.2
        boxes = [
            (1.0,  'Leg Simulation\nBoundary Voltages\n(208-dim)', '#D6E4F0','#2060A0'),
            (3.2,  'HTV\nPre-reconstruction\nAlgorithm',           '#D6E4F0','#2060A0'),
            (5.6,  'Pre-reconstructed\nImage (with Artifacts)',    '#FFE0B2','#E65100'),
            (8.0,  'BAM-R2UNet\nPost-processing\nNetwork',         '#E8F5E9','#1B5E20'),
            (10.6, 'WGAN\nAdversarial\nTraining',                  '#F3E5F5','#4A148C'),
            (13.0, 'Reconstructed\nImage Output',                  '#D6E4F0','#2060A0'),
        ]
        for bx, txt, fc, ec in boxes:
            ax.add_patch(mpatches.FancyBboxPatch((bx-bw/2,2.0-bh/2),bw,bh,
                         boxstyle='round,pad=0.12',fc=fc,ec=ec,lw=2))
            ax.text(bx,2.0,txt,ha='center',va='center',fontsize=9.5,fontweight='bold')
            if bx < 13.0:
                ax.annotate('',xy=(bx+bw/2+0.2,2.0),xytext=(bx+bw/2,2.0),
                            arrowprops=dict(arrowstyle='->',color='#333',lw=2))
        for ax_,ay_,txt,fc,ec in [(8.0,3.6,'RecurrentBlock\n+ BAM Module','#B2EBF2','#006064'),
                                   (10.6,3.6,'Leg Anatomy\nPrior Loss','#FFF9C4','#F57F17')]:
            ax.add_patch(mpatches.FancyBboxPatch((ax_-0.85,ay_-0.45),1.7,0.9,
                         boxstyle='round,pad=0.1',fc=fc,ec=ec,lw=1.5,linestyle='--'))
            ax.text(ax_,ay_,txt,ha='center',va='center',fontsize=8.5)
            ax.annotate('',xy=(ax_,2.0+bh/2+0.05),xytext=(ax_,ay_-0.45),
                        arrowprops=dict(arrowstyle='->',color='#888',lw=1.5))
        plt.title('Figure 7: Leg EIT Post-processing Algorithm Flowchart with Boundary Attention',fontsize=13,pad=10)
        return self._savefig(fig,'fig7_algorithm_flowchart.png')

    def plot_bam_visualization(self, htv_img, true_img, pred_img):
        from scipy.ndimage import sobel as sp_sobel
        from scipy.signal import convolve2d as sp_conv
        def _sobel(x): sx=sp_sobel(x,1); sy=sp_sobel(x,0); return np.sqrt(sx**2+sy**2)
        def _lap(x):
            k=np.array([[0,-1,0],[-1,4,-1],[0,-1,0]],dtype=np.float32)
            return np.abs(sp_conv(x,k,mode='same',boundary='symm'))
        def _sig(x): return 1/(1+np.exp(-np.clip(x,-20,20)))
        h,t,p = htv_img.squeeze(), true_img.squeeze(), pred_img.squeeze()
        sg = _sobel(h); lap = _lap(h)
        attn = gaussian_filter(_sig((sg+0.5*lap-sg.mean())/(sg.std()+1e-8)), 1.0)
        fig = plt.figure(figsize=(14,9))
        gs  = gridspec.GridSpec(2,4,figure=fig,hspace=0.35,wspace=0.3)
        items = [(gs[0,0],t,'True Conductivity Map',EIT_CMAP,0,2),(gs[0,1],h,'HTV Pre-reconstruction',EIT_CMAP,0,2),
                 (gs[0,2],sg,'Sobel Edge Response','hot',None,None),(gs[0,3],lap,'Laplacian Boundary Map','hot',None,None),
                 (gs[1,0],attn,'BAM Attention Weight Map','plasma',0,1),(gs[1,1],p,'BAM-R2UNet Output',EIT_CMAP,0,2),
                 (gs[1,2],np.abs(h-t),'HTV Error Map','Reds',0,1),(gs[1,3],np.abs(p-t),'BAM-R2UNet Error Map','Reds',0,1)]
        for spec,img,ttl,cm,vmin,vmax in items:
            a = fig.add_subplot(spec)
            kw = dict(cmap=cm,interpolation='nearest')
            if vmin is not None: kw['vmin']=vmin; kw['vmax']=vmax
            im = a.imshow(img,**kw); a.set_title(ttl,fontsize=10); a.axis('off')
            plt.colorbar(im,ax=a,fraction=0.046,pad=0.04)
        plt.suptitle('BAM Feature Map Visualization Analysis',fontsize=13)
        return self._savefig(fig,'bam_visualization.png')

    def plot_reconstruction_comparison(self, samples_dict, title, fname, n_show=7):
        methods = list(samples_dict.keys())
        labels  = {'model':'True Model','htv':'HTV Pre-recon','bam_r2unet':'BAM-R2UNet',
                   'dncnn':'DnCNN','unet':'U-Net'}
        fig, axes = plt.subplots(len(methods), n_show, figsize=(n_show*2.3, len(methods)*2.5))
        if len(methods)==1: axes=axes[None]
        im = None
        for ri, m in enumerate(methods):
            for ci, img in enumerate(samples_dict[m][:n_show]):
                ax = axes[ri,ci]
                im = ax.imshow(img.squeeze(),cmap=EIT_CMAP,vmin=0,vmax=2,interpolation='nearest')
                ax.axis('off')
                if ci==0: ax.set_ylabel(labels.get(m,m),fontsize=11,labelpad=4)
                ax.set_title(str(ci+1),fontsize=10)
        cbar_ax=fig.add_axes([0.93,0.1,0.012,0.8])
        fig.colorbar(im,cax=cbar_ax,label='Conductivity (S/m)')
        plt.suptitle(title,fontsize=12,y=1.01)
        plt.tight_layout(rect=[0,0,0.93,1])
        return self._savefig(fig,fname)

    def plot_training_curves(self, history):
        fig, axes = plt.subplots(2,3,figsize=(15,9))
        pairs = [('g_loss','#E53935','Generator Loss','Loss'),('d_loss','#1E88E5','Discriminator Loss','Loss'),
                 ('val_rmse','#43A047','Validation RMSE','RMSE'),('val_ssim','#FB8C00','Validation SSIM','SSIM'),
                 ('val_psnr','#8E24AA','Validation PSNR','dB'),('lr_g','#00897B','Learning Rate','LR')]
        for ax,(k,c,ttl,yl) in zip(axes.flat, pairs):
            v = history.get(k,[])
            if not v: continue
            x = range(1,len(v)+1)
            ax.plot(x,v,color=c,lw=2,alpha=0.8); ax.fill_between(x,v,alpha=0.15,color=c)
            ax.set_title(ttl,fontsize=11); ax.set_xlabel('Epoch'); ax.set_ylabel(yl); ax.grid(True,alpha=0.3)
        plt.suptitle('WGAN-BAM-R2UNet Training Process Monitoring',fontsize=14); plt.tight_layout()
        return self._savefig(fig,'training_curves.png')

    def plot_metrics_summary(self, metrics_dict):
        conditions = ['Noise-free','SNR=30dB','SNR=45dB','SNR=55dB']
        methods    = list(metrics_dict.keys())
        colors     = ['#4472C4','#ED7D31','#A9D18E','#FF0000','#7030A0'][:len(methods)]
        fig = plt.figure(figsize=(16,12))
        gs  = gridspec.GridSpec(3,2,figure=fig,hspace=0.55,wspace=0.30)
        x   = np.arange(len(conditions)); w = 0.8/len(methods)
        for gi,(metric_key,ylabel,title) in enumerate([('rmse','Mean RMSE','RMSE Comparison (lower is better)'),
                                                        ('ssim','Mean SSIM','SSIM Comparison (higher is better)')]):
            ax = fig.add_subplot(gs[0,gi])
            for mi,(m,c) in enumerate(zip(methods,colors)):
                vals = [metrics_dict[m][cd][metric_key] for cd in conditions]
                bars = ax.bar(x+(mi-len(methods)/2+0.5)*w, vals, w*0.9, label=m, color=c, alpha=0.88, edgecolor='black', lw=0.6)
                for bar,v in zip(bars,vals):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003, f'{v:.3f}', ha='center', va='bottom', fontsize=7.5)
            ax.set_xticks(x); ax.set_xticklabels(conditions,fontsize=9)
            ax.set_ylabel(ylabel); ax.set_title(title,fontsize=11)
            ax.legend(fontsize=9); ax.grid(axis='y',alpha=0.3)
        ax3 = fig.add_subplot(gs[1,:])
        snr_x = [0,30,45,55]
        for m,c in zip(methods,colors):
            vals = [metrics_dict[m][cd]['psnr'] for cd in conditions]
            ax3.plot(snr_x,vals,'o-',color=c,lw=2.5,ms=8,label=m)
            for xi,v in zip(snr_x,vals):
                ax3.annotate(f'{v:.1f}',(xi,v),textcoords='offset points',xytext=(0,8),ha='center',fontsize=8.5)
        ax3.set_xlabel('SNR (dB)  [0=Noise-free]',fontsize=11); ax3.set_ylabel('PSNR (dB)')
        ax3.set_title('PSNR vs Noise Level',fontsize=11); ax3.legend(fontsize=10); ax3.grid(True,alpha=0.3)
        ax4 = fig.add_subplot(gs[2,:])
        ax4.axis('off')
        col_labels = ['Method']+[f'{c}\nRMSE↓' for c in conditions]+[f'{c}\nSSIM↑' for c in conditions]
        tdata = [[m]+[f'{metrics_dict[m][c]["rmse"]:.4f}' for c in conditions]+
                     [f'{metrics_dict[m][c]["ssim"]:.4f}' for c in conditions] for m in methods]
        tbl = ax4.table(cellText=tdata,colLabels=col_labels,cellLoc='center',loc='center')
        tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1.0,1.8)
        for j in range(len(col_labels)): tbl[(0,j)].set_facecolor('#2F5496'); tbl[(0,j)].set_text_props(color='white',fontweight='bold')
        if 'BAM-R2UNet' in methods:
            bi = methods.index('BAM-R2UNet')+1
            for j in range(len(col_labels)): tbl[(bi,j)].set_facecolor('#E2EFDA')
        ax4.set_title('Table 1/2: Performance Metrics Summary',fontsize=11,pad=15)
        plt.suptitle('BAM-R2UNet vs Baseline Algorithms',fontsize=14,y=1.01)
        return self._savefig(fig,'metrics_summary.png')

    def plot_ablation(self, ablation_results):
        names = list(ablation_results.keys())
        colors = ['#FFC107' if 'BAM-R2UNet' in n else '#90A4AE' for n in names]
        x = np.arange(len(names))
        fig, axes = plt.subplots(1,3,figsize=(14,5))
        for ax,(vals,yl,ttl,fmt) in zip(axes,[
            ([ablation_results[n]['rmse'] for n in names],'RMSE','RMSE (lower is better)','.4f'),
            ([ablation_results[n]['ssim'] for n in names],'SSIM','SSIM (higher is better)','.4f'),
            ([ablation_results[n]['psnr'] for n in names],'PSNR(dB)','PSNR (higher is better)','.2f'),
        ]):
            bars = ax.bar(x,vals,color=colors,edgecolor='black',lw=0.8,alpha=0.9)
            for bar,v in zip(bars,vals):
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+(max(vals)-min(vals))*0.02,
                        format(v,fmt),ha='center',va='bottom',fontsize=9.5)
            ax.set_xticks(x); ax.set_xticklabels(names,rotation=25,ha='right',fontsize=9)
            ax.set_ylabel(yl); ax.set_title(ttl,fontsize=11); ax.grid(axis='y',alpha=0.3)
        plt.suptitle('Ablation Study: Contribution Analysis of Each Module',fontsize=13); plt.tight_layout()
        return self._savefig(fig,'ablation_study.png')

    def plot_snr_robustness(self, robustness_dict):
        fig, axes = plt.subplots(1,3,figsize=(15,5))
        cm = {'HTV':'#1E88E5','BAM-R2UNet':'#E53935','DnCNN':'#43A047','U-Net':'#FB8C00'}
        for m, data in robustness_dict.items():
            c = cm.get(m,'#888')
            for ax,(vals,yl,ttl) in zip(axes,[
                (data['rmse'],'RMSE','RMSE vs SNR'),
                (data['ssim'],'SSIM','SSIM vs SNR'),
                (data['psnr'],'PSNR(dB)','PSNR vs SNR')]):
                ax.plot(data['snr'],vals,'o-',color=c,lw=2.5,ms=7,label=m)
                ax.set_xlabel('SNR (dB)',fontsize=11); ax.set_ylabel(yl); ax.set_title(ttl,fontsize=11); ax.grid(True,alpha=0.3)
        for ax in axes: ax.legend(fontsize=9)
        axes[1].set_ylim(0,1.05)
        plt.suptitle('Noise Robustness Comparison',fontsize=13); plt.tight_layout()
        return self._savefig(fig,'snr_robustness.png')

    def plot_tissue_segmentation(self, true_img, pred_img, label_map):
        tcmap = matplotlib.colors.ListedColormap(
            ['#000000','#FFB3BA','#FFD700','#FF6B6B','#4A90D9','#87CEEB','#FF4500','#98FB98','#FF69B4'])
        tnames = ['Background','Skin','Fat','Muscle','Compact Bone','Cancellous Bone','Blood Vessel','Nerve','Anomaly']
        fig, axes = plt.subplots(1,4,figsize=(14,4))
        self._imshow(axes[0], true_img.squeeze(), 'True Conductivity')
        self._imshow(axes[1], pred_img.squeeze(), 'BAM-R2UNet Reconstruction')
        axes[2].imshow(label_map,cmap=tcmap,vmin=0,vmax=8,interpolation='nearest')
        axes[2].set_title('Tissue Label Map',fontsize=10); axes[2].axis('off')
        axes[2].legend(handles=[mpatches.Patch(color=tcmap(i/8),label=n) for i,n in enumerate(tnames)],
                       loc='lower right',fontsize=6.5,framealpha=0.8,ncol=2)
        diff = np.abs(true_img.squeeze()-pred_img.squeeze())
        im = axes[3].imshow(diff,cmap='jet',vmin=0,vmax=0.5,interpolation='nearest')
        axes[3].set_title('Absolute Error Map',fontsize=10); axes[3].axis('off')
        plt.colorbar(im,ax=axes[3],fraction=0.046,label='|True - Reconstruction|')
        plt.suptitle('Leg Multi-tissue Segmentation and Conductivity Reconstruction Results',fontsize=12); plt.tight_layout()
        return self._savefig(fig,'tissue_segmentation.png')