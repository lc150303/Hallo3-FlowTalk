'''
DmelProcessor: Extract dMel (Discretized Log-Mel) features from audio files.
Integrates Apple's dmel project for audio feature extraction.
Used as an alternative to Wav2Vec2-based AudioProcessor for noise-input injection.
'''
import math
import os
import sys

import librosa
import numpy as np
import torch
import torch.nn.functional as F

# Add dmel project to path
_DMEL_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', 'dmel'))
if _DMEL_ROOT not in sys.path:
    sys.path.insert(0, _DMEL_ROOT)

from dmel.dmel import LogMelFbank, DiscretizedLogMelFbank
from .util import resample_audio


class DmelProcessor:
    """
    Extract dMel features from audio files for diffusion model input.

    Pipeline:
        1. Optional vocal separation (reuse AudioProcessor's separator)
        2. Extract log-mel filterbank features
        3. Discretize and inverse-discretize to get quantized continuous values
        4. Interpolate to target video frame length

    Args:
        n_filterbank (int): Number of mel filterbank channels (default: 80)
        n_bits (int): Quantization bits (default: 8, i.e. 256 bins)
        sampling_freq (int): Audio sampling rate in Hz (default: 16000)
        device (str): Compute device
    """
    def __init__(
        self,
        n_filterbank: int = 80,
        n_bits: int = 8,
        sampling_freq: int = 16000,
        device: str = "cuda:0",
    ) -> None:
        self.n_filterbank = n_filterbank
        self.n_bits = n_bits
        self.sampling_freq = sampling_freq
        self.device = device

        # Build the dMel feature extractor
        logmelfbank = LogMelFbank(
            sampling_freq=sampling_freq,
            n_filterbank=n_filterbank,
            device=torch.device(device),
        )
        self.dmel_extractor = DiscretizedLogMelFbank(
            logmelfbank=logmelfbank,
            n_bits=n_bits,
            device=torch.device(device),
        )

    def preprocess(
        self,
        wav_file: str,
        target_length: int,
        audio_separator=None,
    ) -> torch.Tensor:
        """
        Extract dMel features from a WAV file and interpolate to target length.

        Args:
            wav_file (str): Path to the WAV audio file
            target_length (int): Target number of video frames to interpolate to
            audio_separator: Optional audio separator instance (from AudioProcessor)

        Returns:
            torch.Tensor: dMel features of shape [target_length, n_filterbank]
        """
        # 1. Vocal separation (if separator provided)
        if audio_separator is not None:
            outputs = audio_separator.separate(wav_file)
            if len(outputs) <= 0:
                raise RuntimeError("Audio separation failed.")
            vocal_audio_file = outputs[0]
            vocal_audio_name, _ = os.path.splitext(vocal_audio_file)
            vocal_audio_file = os.path.join(audio_separator.output_dir, vocal_audio_file)
            vocal_audio_file = resample_audio(
                vocal_audio_file,
                os.path.join(audio_separator.output_dir, f"{vocal_audio_name}-16k.wav"),
                self.sampling_freq,
            )
        else:
            vocal_audio_file = wav_file

        # 2. Load audio
        speech_array, _ = librosa.load(vocal_audio_file, sr=self.sampling_freq)
        audio_tensor = torch.from_numpy(speech_array).float().unsqueeze(0).to(self.device)  # [1, T_samples]

        # 3. Extract dMel features (discretize + inverse discretize → quantized continuous)
        with torch.no_grad():
            dmel_ids, _ = self.dmel_extractor(audio_tensor)  # [1, T_audio+2, C_mel] (with BOS/EOS)
            # Remove BOS and EOS tokens
            dmel_ids = dmel_ids[:, 1:-1, :]  # [1, T_audio, C_mel]
            dmel_features = self.dmel_extractor.inv_discretize_func(dmel_ids)  # [1, T_audio, C_mel]

        # 4. Interpolate to target video frame length
        # F.interpolate expects [B, C, L] format
        dmel_features = dmel_features.permute(0, 2, 1)  # [1, C_mel, T_audio]
        dmel_features = F.interpolate(
            dmel_features,
            size=target_length,
            mode="linear",
            align_corners=False,
        )
        dmel_features = dmel_features.permute(0, 2, 1)  # [1, target_length, C_mel]

        dmel_features = dmel_features.squeeze(0).cpu().detach()  # [target_length, C_mel]
        return dmel_features
