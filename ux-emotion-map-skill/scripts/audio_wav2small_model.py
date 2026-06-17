from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
from transformers import PretrainedConfig, Wav2Vec2PreTrainedModel

TARGET_SAMPLE_RATE = 16000
WAV2SMALL_MODEL_ID = "audeering/wav2small"
LOCAL_AUDIO_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "audio_emotion"


class Spectrogram(nn.Module):
    def __init__(self, n_fft: int = 64, n_time: int = 64, hop_length: int = 32) -> None:
        super().__init__()
        fft_window = librosa.filters.get_window("hann", n_time, fftbins=True)
        fft_window = librosa.util.pad_center(fft_window, size=n_time)
        out_channels = n_fft // 2 + 1
        x, y = np.meshgrid(np.arange(n_time), np.arange(n_fft))
        omega = np.exp(-2 * np.pi * 1j / n_time)
        dft_matrix = np.power(omega, x * y) * fft_window[None, :]
        dft_matrix = dft_matrix[0:out_channels, :][:, None, :]

        self.conv_real = nn.Conv1d(1, out_channels, n_fft, stride=hop_length, bias=False)
        self.conv_imag = nn.Conv1d(1, out_channels, n_fft, stride=hop_length, bias=False)
        self.conv_real.weight.data = torch.tensor(np.real(dft_matrix), dtype=self.conv_real.weight.dtype)
        self.conv_imag.weight.data = torch.tensor(np.imag(dft_matrix), dtype=self.conv_imag.weight.dtype)
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        x = input_values[:, None, :]
        real = self.conv_real(x)
        imag = self.conv_imag(x)
        return real**2 + imag**2


class LogmelFilterBank(nn.Module):
    def __init__(self, sr: int = TARGET_SAMPLE_RATE, n_fft: int = 64, n_mels: int = 26, fmin: float = 0.0) -> None:
        super().__init__()
        fmax = sr // 2
        mel = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax).T
        self.register_buffer("melW", torch.tensor(mel, dtype=torch.float32))
        self.register_buffer("amin", torch.tensor([1e-10], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.matmul(x[:, None, :, :].transpose(2, 3), self.melW)
        x = torch.where(x > self.amin, x, self.amin)
        return 10 * torch.log10(x)


class Conv(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=stride, padding=padding, bias=False)
        self.norm = nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        return torch.relu_(x)


class Vgg7(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = Conv(1, 13)
        self.l2 = Conv(13, 13)
        self.l3 = Conv(13, 13)
        self.maxpool_A = nn.MaxPool2d(3, stride=2, padding=1)
        self.l4 = Conv(13, 13)
        self.l5 = Conv(13, 13)
        self.l6 = Conv(13, 13)
        self.l7 = Conv(13, 13)
        self.lin = nn.Conv2d(13, 13, 1, padding=0, stride=1)
        self.sof = nn.Conv2d(13, 13, 1, padding=0, stride=1)
        self.spectrogram_extractor = Spectrogram()
        self.logmel_extractor = LogmelFilterBank()

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = _prenorm(x, attention_mask=attention_mask)
        x = self.spectrogram_extractor(x)
        x = self.logmel_extractor(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.maxpool_A(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.lin(x) * self.sof(x).softmax(2)
        x = x.sum(2)
        x = torch.cat([x, torch.bmm(x, x.transpose(1, 2))], 2)
        return x.reshape(-1, 338)


class Wav2SmallConfig(PretrainedConfig):
    model_type = "wav2vec2"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.half_mel = 13
        self.n_fft = 64
        self.n_time = 64
        self.hidden = 2 * self.half_mel * self.half_mel
        self.hop = self.n_time // 2


class Wav2Small(Wav2Vec2PreTrainedModel):
    config_class = Wav2SmallConfig

    def __init__(self, config: Wav2SmallConfig) -> None:
        super().__init__(config)
        self.vgg7 = Vgg7()
        self.adv = nn.Linear(config.hidden, 3)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.vgg7(input_values, attention_mask=attention_mask)
        return self.adv(x)


def _prenorm(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    if attention_mask is not None:
        n = attention_mask.sum(1, keepdim=True)
        x = x - x.sum(1, keepdim=True) / n
        var = (x * x).sum(1, keepdim=True) / n
    else:
        x = x - x.mean(1, keepdim=True)
        var = (x * x).mean(1, keepdim=True)
    return x / torch.sqrt(var + 1e-7)


def resolve_wav2small_source() -> str:
    local_dir = LOCAL_AUDIO_MODEL_DIR / "wav2small"
    if (local_dir / "pytorch_model.bin").is_file() or (local_dir / "model.safetensors").is_file():
        return str(local_dir)
    return WAV2SMALL_MODEL_ID


def load_wav2small(device: torch.device) -> Wav2Small:
    model = Wav2Small.from_pretrained(resolve_wav2small_source()).to(device)
    model.eval()
    return model
