import os, random
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import matplotlib.font_manager as fm
import matplotlib

BASE_DIR = Path(__file__).resolve().parent

_USE_GPU = torch.cuda.is_available()

CFG = {

    'img_size':        64,
    'n_electrodes':    16,
    'n_measurements':  208,
    # ★ CPU mode: significantly reduce sample size; restore to 4800 when GPU is available
    'n_samples':       200  if not _USE_GPU else 4800,
    'train_ratio':     0.80,
    'val_ratio':       0.10,

    'batch_size':      16   if not _USE_GPU else 16,
    'epochs':          5    if not _USE_GPU else 120,
    'lr_g':            2e-4 if not _USE_GPU else 1e-4,
    'lr_d':            4e-4,
    'lambda_gp':       10.0,
    'lambda_pixel':    100.0,
    'lambda_edge':     30.0,
    'lambda_layer':    20.0,
    'lambda_tv':       5.0,
    'lambda_ssim':     10.0,
    'lambda_hist':     2.0,

    'n_critic':        1    if not _USE_GPU else 5,

    'base_ch':         8    if not _USE_GPU else 32,
    'recurrent_t':     1    if not _USE_GPU else 2,
    # Output
    'output_dir':      str(BASE_DIR / 'eit_outputs'),
    'save_interval':   5    if not _USE_GPU else 20,
    'seed':            42,
    'device':          'cuda' if _USE_GPU else 'cpu',
}

def _setup_chinese_font():
    """Try to set up Chinese font for matplotlib"""
    candidates = [
        'SimHei', 'Microsoft YaHei', 'STHeiti', 'PingFang SC',
        'Heiti SC', 'Noto Sans CJK SC', 'Noto Sans SC',
        'WenQuanYi Micro Hei', 'WenQuanYi Zen Hei',
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams['font.family'] = name
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f'  [Font] Using: {name}')
            return

    sys_paths = [
        r'C:\Windows\Fonts',
        '/usr/share/fonts', '/System/Library/Fonts',
        os.path.expanduser('~/.fonts'),
    ]
    for root in sys_paths:
        if not os.path.isdir(root): continue
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith('.ttf') and any(
                        kw in f.lower() for kw in
                        ['simhei','yahei','heiti','noto','wenquanyi']):
                    try:
                        prop = fm.FontProperties(fname=os.path.join(dirpath, f))
                        matplotlib.rcParams['font.family'] = prop.get_name()
                        matplotlib.rcParams['axes.unicode_minus'] = False
                        print(f'  [Font] Loaded: {f}')
                        return
                    except Exception:
                        pass
    print('  [Font] Warning: Chinese font not found, text may display as squares')
    matplotlib.rcParams['axes.unicode_minus'] = False

_setup_chinese_font()

EIT_CMAP = LinearSegmentedColormap.from_list(
    'eit', ['#000033','#002060','#0070C0','#00B0F0',
            '#92D050','#FFFF00','#FF7700','#FF0000','#FFFFFF'])

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CFG['seed'])
os.makedirs(CFG['output_dir'], exist_ok=True)


print(f'  [Config] device={CFG["device"]}   samples={CFG["n_samples"]}'
      f'  Epochs={CFG["epochs"]}  base_ch={CFG["base_ch"]}'
      f'  n_critic={CFG["n_critic"]}  batch={CFG["batch_size"]}')