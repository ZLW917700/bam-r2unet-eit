> BAM-R2UNet: Boundary Attention Enhanced Recurrent Residual U-Net for Leg Electrical Impedance Tomography (EIT) Post-processing

## 📌 Overview

This repository provides the official implementation of a novel post-processing framework for Electrical Impedance Tomography (EIT) of the lower limb. The proposed method integrates:

- Boundary Attention Module (BAM): Enhances edge and structural information preservation
- Recurrent Residual U-Net (R2UNet): Captures multi-scale features with iterative refinement
- WGAN-GP: Adversarial training with gradient penalty for realistic reconstruction
- Anatomy-aware Loss: Multi-component loss combining pixel, edge, layer, TV, SSIM, and histogram constraints

The model takes HTV-preprocessed EIT images as input and outputs high-quality conductivity maps with preserved tissue boundaries.

## ✨ Key Features

- 📊 Complete Simulation Pipeline: Leg phantom generation, EIT forward solver, HTV reconstruction
- 🧠 Multiple Models: BAM-R2UNet, DnCNN, and U-Net baselines
- 🔧 Advanced Training: WGAN-GP with anatomy-aware prior loss
- 📈 Comprehensive Evaluation: RMSE, SSIM, PSNR metrics with noise robustness analysis
- 📊 Visualization Tools: Training curves, reconstruction comparisons, ablation studies

## 📁 Project Structure

```
bam-r2unet-eit/
├── config.py          # Configuration parameters
├── dataset.py         # Dataset generation and loading
├── models.py          # Model definitions (BAM-R2UNet, DnCNN, U-Net)
├── losses.py          # Loss functions (Anatomy prior, SSIM, etc.)
├── trainer.py         # WGAN-GP trainer implementation
├── visualizer.py      # Visualization utilities
├── main.py            # Main training and evaluation pipeline
└── eit_outputs/       # Output directory (models, figures, logs)
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/bam-r2unet-eit.git
cd bam-r2unet-eit

# Install dependencies
pip install torch torchvision numpy scipy matplotlib
```

### Run Training

```bash
# Default configuration
python main.py

# With custom parameters
python main.py --epochs 200 --batch_size 16 --n_samples 4800 --device cuda
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 120 | Number of training epochs |
| `--batch_size` | 16 | Batch size |
| `--n_samples` | 4800 | Number of simulation samples |
| `--base_ch` | 32 | Base channels for U-Net |
| `--lr_g` | 1e-4 | Generator learning rate |
| `--lr_d` | 4e-4 | Discriminator learning rate |
| `--device` | cuda | Device (cuda/cpu) |
| `--seed` | 42 | Random seed |


## 📄 Citation

If you find this work useful for your research, please cite:

```bibtex
@article{bam-r2unet-eit,
  title={BAM-R2UNet: Boundary Attention Enhanced Recurrent Residual U-Net for Leg Electrical Impedance Tomography},
  author={Luwen Zhang},
  journal={},
  year={2026}
}
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgements

- MDPI Sensors Journal for the manuscript submission guidance
- PyTorch community for excellent deep learning frameworks

---

Author: Luwen Zhang 
Contact: wuwanggzu@163.com
```

