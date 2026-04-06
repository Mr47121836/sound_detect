import torch
from torch.utils.data import Dataset
import torchaudio
import pandas as pd
from pathlib import Path
import os

class AudioAnomalyDataset(Dataset):
    """
    MIMII / DCASE 异常声音检测专用 Dataset
    只返回 Log-Mel Spectrogram，适合 Autoencoder 训练
    """
    def __init__(self, 
                 csv_path: str,
                # split: str = None,           # 支持 "train", "val", "test_normal", "test_abnormal"
                 sample_rate: int = 16000,
                 n_mels: int = 128,           # 关键参数，默认128
                 max_wav_value: float = 32768.0,
                 filter_length: int = 1024,
                 hop_length: int = 512,
                 win_length: int = 1024,
                 cache_dir: str = "mel_cache",
                 shuffle: bool = True):
        
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.max_wav_value = max_wav_value
        self.filter_length = filter_length
        self.hop_length = hop_length
        self.win_length = win_length
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 读取 CSV
        self.df = pd.read_csv(csv_path)
        # if split is not None:
        #     self.df = self.df[self.df['split'] == split].reset_index(drop=True)

        print(f"AudioAnomalyDataset 加载完成: {len(self.df)} 条样本  | n_mels={n_mels}")

        if shuffle :
            self.df = self.df.sample(frac=1, random_state=1234).reset_index(drop=True)

        # Mel Spectrogram 变换器
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=filter_length,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
            mel_scale='htk',
            norm='slaney'
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype='power')

    def __len__(self):
        return len(self.df)

    def get_audio(self, filename: str):
        """返回 Log-Mel Spectrogram [n_mels, T]"""
        cache_path = self.cache_dir / Path(filename).with_suffix('.mel.pt').name

        if cache_path.exists():
            spec = torch.load(cache_path, weights_only=True)
        else:
            waveform, sr = torchaudio.load(filename)
            
            # 重采样
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
                waveform = resampler(waveform)
            
            # 转为单声道
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # 计算 Mel 谱图并转 Log
            mel = self.mel_transform(waveform)                    # [1, n_mels, T]
            spec = self.amplitude_to_db(mel).squeeze(0)           # [n_mels, T]

            # 保存缓存
            torch.save(spec, cache_path)

        return spec

    def __getitem__(self, index):
        row = self.df.iloc[index]
        wav_path = row['path']
        label = int(row['label'])

        spec = self.get_audio(wav_path)          # [n_mels, T]

        return {
            "spec": spec,                        # [n_mels, T]
            "label": label,
            "path": wav_path
        }


# ==================== Collate 函数（已修复） ====================
def anomaly_collate_fn(batch):
    """正确的 padding collate，支持变长音频"""
    specs = [item["spec"] for item in batch]      # list of [n_mels, T_i]
    labels = [item["label"] for item in batch]
    paths = [item["path"] for item in batch]

    # 获取最大时间长度
    max_t = max(spec.size(1) for spec in specs)
    n_mels = specs[0].size(0)

    # 创建 padded tensor: [B, n_mels, max_T]
    spec_padded = torch.zeros(len(batch), n_mels, max_t, dtype=specs[0].dtype)
    spec_lengths = torch.LongTensor([spec.size(1) for spec in specs])

    for i, spec in enumerate(specs):
        spec_padded[i, :, :spec.size(1)] = spec   # ← 正确赋值

    labels = torch.tensor(labels, dtype=torch.long)

    return {
        "spec": spec_padded,          # [B, n_mels, max_T]
        "spec_lengths": spec_lengths,
        "label": labels,
        "path": paths
    }