"""Python re-implementation of the TorchScript `wav2mel.pt` shipped with the D-vector encoder.

The released archive (yistLin/dvector `Wav2Mel`, scripted with torchaudio 0.8) calls the
TorchScript op `torchaudio::sox_effects_apply_effects_tensor`, which newer torchaudio builds no
longer register, so `torch.jit.load` fails. This module reproduces the scripted graph with the
exact constants stored in that archive:

    SoxEffects:  channels 1 -> rate 16000 -> norm -3.0 -> silence 1 0.1 1.0% -1 0.1 1.0%
    LogMel:      MelSpectrogram(sr=16000, n_fft=400, win=400, hop=160, f_min=50, n_mels=40,
                                power=2, htk mel scale, no norm) -> clamp(1e-9) -> log

torchaudio needs an unversioned `libsox.so` on LD_LIBRARY_PATH for the sox effects.
"""
import torch
import torchaudio


class Wav2Mel(torch.nn.Module):
    def __init__(self, sample_rate=16000, norm_db=-3.0, sil_threshold=1.0, sil_duration=0.1,
                 fft_window_ms=25.0, fft_hop_ms=10.0, f_min=50.0, n_mels=40):
        super().__init__()
        self.effects = [
            ["channels", "1"],
            ["rate", f"{sample_rate}"],
            ["norm", f"{norm_db}"],
            ["silence", "1", f"{sil_duration}", f"{sil_threshold}%", "-1", f"{sil_duration}", f"{sil_threshold}%"],
        ]
        self.melspectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=int(sample_rate * fft_window_ms / 1000),
            hop_length=int(sample_rate * fft_hop_ms / 1000),
            f_min=f_min,
            n_mels=n_mels,
        )

    def forward(self, wav_tensor, sample_rate):
        wav_tensor, _ = torchaudio.sox_effects.apply_effects_tensor(wav_tensor, sample_rate, self.effects, True)
        mel_tensor = self.melspectrogram(wav_tensor).squeeze(0).T  # (frames, n_mels)
        return torch.log(torch.clamp(mel_tensor, min=1e-9))
