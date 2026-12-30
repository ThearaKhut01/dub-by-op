# app/engines/separator.py
"""Vocal/BGM separation via lightweight ONNX MDX-Net/UVR (primary) and optional HTDemucs 6-stem."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import soundfile as sf

from app.core.config import (
    GLOBAL_MEMORY_REGISTRY,
    get_onnx_providers,
    is_cuda_runtime_error,
)
from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg

logger = logging.getLogger("dub_by_op.separator")


@dataclass
class SeparationResult:
    vocals_wav: Path
    bgm_wav: Path
    engine_used: str
    device_used: str


def _stft_stereo(audio: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Compute complex STFT for stereo audio shape (2, N) -> (2, freq_bins, frames) using pure NumPy."""
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    pad = n_fft // 2
    padded = np.pad(audio, ((0, 0), (pad, pad)), mode="reflect")
    total = padded.shape[1]
    n_frames = 1 + (total - n_fft) // hop_length
    out = np.empty((2, n_fft // 2 + 1, n_frames), dtype=np.complex64)
    for ch in range(2):
        # Strided framing for fast vectorized FFT
        strides = (padded.strides[1] * hop_length, padded.strides[1])
        frames = np.lib.stride_tricks.as_strided(
            padded[ch],
            shape=(n_frames, n_fft),
            strides=strides,
        )
        spec = np.fft.rfft(frames * window[None, :], axis=1)
        out[ch] = spec.T
    return out


def _istft_stereo(spec: np.ndarray, n_fft: int, hop_length: int, length: int) -> np.ndarray:
    """Inverse STFT for stereo complex spectrum (2, freq_bins, frames) -> (2, length)."""
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    win_sq = window * window
    n_frames = spec.shape[2]
    expected_len = n_fft + hop_length * (n_frames - 1)
    pad = n_fft // 2
    out = np.zeros((2, expected_len), dtype=np.float32)
    norm = np.zeros(expected_len, dtype=np.float32)

    for ch in range(2):
        frames = np.fft.irfft(spec[ch].T, n=n_fft, axis=1).astype(np.float32)
        for i in range(n_frames):
            pos = i * hop_length
            out[ch, pos : pos + n_fft] += frames[i] * window
            if ch == 0:
                norm[pos : pos + n_fft] += win_sq

    norm = np.maximum(norm, 1e-8)
    out /= norm[None, :]
    out = out[:, pad : pad + length]
    return np.clip(out, -1.0, 1.0)


def _resolve_mdx_params(onnx_path: Path, dim_f: int, dim_t: int) -> Tuple[int, int, float]:
    """Return official UVR5 (n_fft, hop_length, compensate) for MDX-Net ONNX models.

    Kim_Vocal_2.onnx (dim_f=3072, dim_t=256) was trained with n_fft=7680, hop_length=1024,
    and amplitude compensation 1.009. Using n_fft=6144 shifts every frequency bin by 25%
    and leaves audible original speech in the subtracted BGM stem.
    """
    name = onnx_path.name.lower()
    hop_length = 1024
    if "kim_vocal_2" in name or "kim_vocal_1" in name or "voc_ft" in name:
        return 7680, hop_length, 1.009
    if dim_f == 3072 and dim_t == 256:
        return 7680, hop_length, 1.009
    if dim_f == 2048:
        return 6144, hop_length, 1.009
    return max(6144, dim_f * 2), hop_length, 1.009


def _suppress_residual_vocal_bleed(
    bgm: np.ndarray,
    vocals: np.ndarray,
    sr: int = 44100,
) -> np.ndarray:
    """Suppress faint residual original voice/reverb left in BGM after linear MDX-Net subtraction.

    Uses a smooth stereo-linked Wiener mask ONLY on time-frequency bins where the extracted
    vocal stem clearly dominates the BGM stem (P_v > 1.5 * P_b), leaving music-only sections
    and stereo imaging untouched (gain = 1.0).
    """
    if bgm.shape[1] < 2048:
        return bgm
    n_fft = 2048
    hop = 512
    spec_b = _stft_stereo(bgm, n_fft=n_fft, hop_length=hop)
    spec_v = _stft_stereo(vocals, n_fft=n_fft, hop_length=hop)

    pow_b = np.mean(np.abs(spec_b) ** 2, axis=0)
    pow_v = np.mean(np.abs(spec_v) ** 2, axis=0)

    ratio = pow_v / (pow_b + 1e-10)
    alpha = np.clip((ratio - 1.5) / 4.5, 0.0, 1.0) * 2.2

    # 5-frame (~58ms) temporal smoothing catches consonant attacks and short vocal reverb tails
    k = 5
    if alpha.shape[1] >= k:
        pad = np.pad(alpha, ((0, 0), (k // 2, k // 2)), mode="edge")
        alpha = sum(pad[:, i : i + alpha.shape[1]] for i in range(k)) / float(k)

    # Gently restrict suppression to human speech + sibilance band (80 Hz - 12 kHz)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    band = np.clip((freqs - 60.0) / 60.0, 0.0, 1.0) * np.clip((13000.0 - freqs) / 2000.0, 0.0, 1.0)
    alpha_band = alpha * band[:, None]

    gain = np.clip(pow_b / (pow_b + alpha_band * pow_v + 1e-10), 0.06, 1.0).astype(np.float32)
    cleaned = _istft_stereo(spec_b * gain[None, :, :], n_fft=n_fft, hop_length=hop, length=bgm.shape[1])
    return np.clip(cleaned, -1.0, 1.0)


class VocalSeparator:
    """Separates clean vocals.wav and music_sfx.wav using ONNX MDX-Net or optional HTDemucs."""

    def __init__(self, prefer_gpu: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self._ort_session = None
        self._loaded_model_path: Optional[Path] = None
        self._device_used = "cpu"

    def unload(self) -> None:
        self._ort_session = None
        self._loaded_model_path = None

    def _load_onnx(self, onnx_path: Path, force_cpu: bool = False):
        import onnxruntime as ort  # type: ignore

        if self._ort_session is not None and self._loaded_model_path == onnx_path and not force_cpu:
            return self._ort_session

        providers = ["CPUExecutionProvider"] if force_cpu else get_onnx_providers(self.prefer_gpu)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self._ort_session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
            active = self._ort_session.get_providers()
            self._device_used = "cuda" if "CUDAExecutionProvider" in active else "cpu"
        except Exception as exc:
            if not force_cpu and is_cuda_runtime_error(exc):
                logger.warning("ONNX MDX-Net GPU init failed (%s); falling back to CPU.", exc)
                self._ort_session = ort.InferenceSession(
                    str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._device_used = "cpu"
            else:
                raise
        self._loaded_model_path = onnx_path
        GLOBAL_MEMORY_REGISTRY.register("separator", onnx_path.name, self.unload)
        return self._ort_session

    def separate(
        self,
        input_wav: Path,
        output_dir: Path,
        model_id: str,
        model_dir: Path,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> SeparationResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        vocals_path = output_dir / "voices.wav"
        bgm_path = output_dir / "music_sfx.wav"

        if cancel_cb is not None and cancel_cb():
            raise InterruptedError("Stopped by user")

        if model_id == "htdemucs-6s":
            return self._separate_htdemucs(input_wav, vocals_path, bgm_path, progress_cb, cancel_cb)

        onnx_files = list(model_dir.glob("*.onnx")) if model_dir.exists() else []
        if not onnx_files:
            raise FileNotFoundError(
                f"MDX-Net ONNX model not found in {model_dir}. Download 'UVR MDX-Net Kim Vocal 2' in Model Manager."
            )

        return self._separate_mdx_onnx(input_wav, vocals_path, bgm_path, onnx_files[0], progress_cb, cancel_cb)

    def _separate_mdx_onnx(
        self,
        input_wav: Path,
        vocals_path: Path,
        bgm_path: Path,
        onnx_path: Path,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> SeparationResult:
        if progress_cb:
            progress_cb(5, "Loading MDX-Net ONNX vocal separator...")

        data, sr = sf.read(str(input_wav), dtype="float32", always_2d=True)
        # Ensure stereo (2, N)
        if data.shape[1] == 1:
            stereo = np.repeat(data.T, 2, axis=0)
        else:
            stereo = data[:, :2].T.copy()

        # Resample to 44100 Hz if needed via linear interpolation / FFmpeg
        orig_sr = sr
        if sr != 44100:
            tmp_44k = vocals_path.parent / "_mix_44k.wav"
            ffmpeg = find_ffmpeg()
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(input_wav), "-ar", "44100", "-ac", "2", str(tmp_44k)],
                check=True,
                creationflags=CREATE_NO_WINDOW,
            )
            data44, _ = sf.read(str(tmp_44k), dtype="float32", always_2d=True)
            stereo = data44[:, :2].T.copy()
            tmp_44k.unlink(missing_ok=True)
            sr = 44100

        session = self._load_onnx(onnx_path)
        inp = session.get_inputs()[0]
        inp_name = inp.name
        shape = inp.shape  # Typically [batch, 4, dim_f, dim_t], e.g. [1, 4, 3072, 256]
        dim_f = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 3072
        dim_t = int(shape[3]) if isinstance(shape[3], int) and shape[3] > 0 else 256
        n_fft, hop_length, compensate = _resolve_mdx_params(onnx_path, dim_f, dim_t)

        total_len = stereo.shape[1]
        chunk_samples = (dim_t - 1) * hop_length
        trim = n_fft // 2
        gen_size = max(hop_length * 16, chunk_samples - 2 * trim)
        overlap = min(hop_length * 8, gen_size // 8)
        step = max(hop_length, gen_size - overlap)

        # Pad both sides by `trim` so boundary STFT edge artifacts are completely discarded
        padded_stereo = np.pad(stereo, ((0, 0), (trim, trim + chunk_samples)), mode="constant")

        vocals_acc = np.zeros_like(stereo, dtype=np.float32)
        weight_acc = np.zeros(total_len, dtype=np.float32)

        starts = list(range(0, max(1, total_len), step))
        total_chunks = len(starts)

        for idx, start in enumerate(starts):
            if cancel_cb is not None and cancel_cb():
                raise InterruptedError("Stopped by user")
            chunk = padded_stereo[:, start : start + chunk_samples]
            if chunk.shape[1] < chunk_samples:
                chunk = np.pad(chunk, ((0, 0), (0, chunk_samples - chunk.shape[1])), mode="constant")

            spec = _stft_stereo(chunk, n_fft=n_fft, hop_length=hop_length)  # (2, n_fft//2+1, T)
            spec_crop = spec[:, :dim_f, :dim_t]
            if spec_crop.shape[2] < dim_t:
                pad_t = dim_t - spec_crop.shape[2]
                spec_crop = np.pad(spec_crop, ((0, 0), (0, 0), (0, pad_t)), mode="constant")

            # Pack real/imag into 4 channels: [L_re, L_im, R_re, R_im]
            x = np.stack(
                [spec_crop[0].real, spec_crop[0].imag, spec_crop[1].real, spec_crop[1].imag],
                axis=0,
            )[None, ...].astype(np.float32)

            try:
                y = session.run(None, {inp_name: x})[0][0]
            except Exception as exc:
                if self._device_used == "cuda" and is_cuda_runtime_error(exc):
                    logger.warning("MDX-Net CUDA inference failed (%s); switching to CPU.", exc)
                    session = self._load_onnx(onnx_path, force_cpu=True)
                    y = session.run(None, {inp_name: x})[0][0]
                else:
                    raise

            pred_spec = np.zeros_like(spec)
            t_lim = min(spec.shape[2], y.shape[2])
            pred_spec[0, :dim_f, :t_lim] = y[0, :, :t_lim] + 1j * y[1, :, :t_lim]
            pred_spec[1, :dim_f, :t_lim] = y[2, :, :t_lim] + 1j * y[3, :, :t_lim]

            chunk_vocals = _istft_stereo(pred_spec, n_fft=n_fft, hop_length=hop_length, length=chunk_samples)
            # Keep only the clean interior [trim : trim + gen_size] free of edge distortion
            valid_end = min(start + gen_size, total_len)
            actual = valid_end - start
            valid_vocals = chunk_vocals[:, trim : trim + actual]

            # Smooth crossfade across chunk overlap to avoid seam clicks
            w = np.ones(actual, dtype=np.float32)
            fade = min(overlap, actual // 4)
            if fade > 0:
                if start > 0:
                    w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if valid_end < total_len:
                    w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

            vocals_acc[:, start:valid_end] += valid_vocals * w[None, :]
            weight_acc[start:valid_end] += w

            if progress_cb:
                pct = 10 + int(82 * (idx + 1) / max(1, total_chunks))
                progress_cb(pct, f"Separating vocals ({idx + 1}/{total_chunks}) on {self._device_used.upper()}...")

            if valid_end >= total_len:
                break

        vocals = (vocals_acc / np.maximum(weight_acc[None, :], 1e-8)) * float(compensate)
        vocals = np.clip(vocals, -1.0, 1.0)
        bgm_raw = np.clip(stereo - vocals, -1.0, 1.0)

        if progress_cb:
            progress_cb(95, "Cleaning residual vocal bleed from BGM stem...")
        bgm = _suppress_residual_vocal_bleed(bgm_raw, vocals, sr=sr)

        sf.write(str(vocals_path), vocals.T, sr, subtype="PCM_16")
        sf.write(str(bgm_path), bgm.T, sr, subtype="PCM_16")

        if progress_cb:
            progress_cb(100, f"Vocal separation complete ({orig_sr}->{sr} Hz, n_fft={n_fft}, {self._device_used.upper()}).")

        return SeparationResult(
            vocals_wav=vocals_path,
            bgm_wav=bgm_path,
            engine_used="mdx-net-onnx",
            device_used=self._device_used,
        )

    def _separate_htdemucs(
        self,
        input_wav: Path,
        vocals_path: Path,
        bgm_path: Path,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> SeparationResult:
        if cancel_cb is not None and cancel_cb():
            raise InterruptedError("Stopped by user")
        try:
            import torch  # type: ignore
            from demucs.apply import apply_model  # type: ignore
            from demucs.pretrained import get_model  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "HTDemucs requires optional packages 'torch' and 'demucs'. "
                "Use the lightweight ONNX MDX-Net separator or install torch+demucs."
            ) from exc

        if progress_cb:
            progress_cb(10, "Loading HTDemucs 6-stem model...")

        device = "cuda" if (self.prefer_gpu and torch.cuda.is_available()) else "cpu"
        model = get_model("htdemucs_6s")
        model.eval()
        data, sr = sf.read(str(input_wav), dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        tensor = torch.from_numpy(data[:, :2].T).unsqueeze(0)

        try:
            model.to(device)
            with torch.no_grad():
                sources = apply_model(model, tensor.to(device), split=True, overlap=0.25, progress=False)[0].cpu().numpy()
        except Exception as exc:
            if device == "cuda" and is_cuda_runtime_error(exc):
                logger.warning("HTDemucs CUDA OOM (%s); falling back to CPU.", exc)
                device = "cpu"
                model.to("cpu")
                with torch.no_grad():
                    sources = apply_model(model, tensor, split=True, overlap=0.25, progress=False)[0].cpu().numpy()
            else:
                raise
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # htdemucs_6s sources: ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano']
        vocal_idx = 3 if sources.shape[0] > 3 else 0
        vocals = sources[vocal_idx]
        bgm = np.sum([sources[i] for i in range(sources.shape[0]) if i != vocal_idx], axis=0)
        sf.write(str(vocals_path), np.clip(vocals.T, -1.0, 1.0), sr, subtype="PCM_16")
        sf.write(str(bgm_path), np.clip(bgm.T, -1.0, 1.0), sr, subtype="PCM_16")

        if progress_cb:
            progress_cb(100, f"HTDemucs 6-stem separation complete ({device.upper()}).")

        return SeparationResult(
            vocals_wav=vocals_path,
            bgm_wav=bgm_path,
            engine_used="htdemucs-6s",
            device_used=device,
        )
