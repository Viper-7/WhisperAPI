import os
import threading
from typing import Any

import anyio
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


MODEL_ID = os.getenv("WHISPER_MODEL_ID", "openai/whisper-large-v3")
DEVICE = os.getenv("WHISPER_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.float16 if DEVICE.startswith("cuda") and torch.cuda.is_available() else torch.float32
RETURN_TIMESTAMPS_DEFAULT = os.getenv("WHISPER_RETURN_TIMESTAMPS", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
    "on",
}

_PIPE_LOCK = threading.Lock()


def _load_pipe():
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID,
            dtype=TORCH_DTYPE,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
    except TypeError:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID,
            torch_dtype=TORCH_DTYPE,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
    model.to(DEVICE)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    pipe_kwargs = {
        "model": model,
        "tokenizer": processor.tokenizer,
        "feature_extractor": processor.feature_extractor,
        "device": DEVICE,
    }
    try:
        return pipeline("automatic-speech-recognition", dtype=TORCH_DTYPE, **pipe_kwargs)
    except TypeError:
        return pipeline("automatic-speech-recognition", torch_dtype=TORCH_DTYPE, **pipe_kwargs)


PIPE = _load_pipe()

app = FastAPI(title="Whisper HTTP API", version="1.0")


def _decode_audio_array(file_bytes: bytes, sampling_rate: int = 16000) -> np.ndarray:
    try:
        from transformers.pipelines.audio_utils import ffmpeg_read

        array = ffmpeg_read(file_bytes, sampling_rate=sampling_rate)
        return array.astype(np.float32, copy=False)
    except Exception:
        import tempfile

        tmp = tempfile.NamedTemporaryFile(suffix=".audio", delete=False)
        try:
            tmp.write(file_bytes)
            tmp.flush()
        finally:
            tmp.close()

        try:
            import soundfile as sf

            array, sr = sf.read(tmp.name, dtype="float32", always_2d=False)
            if sr != sampling_rate:
                raise RuntimeError(f"soundfile decoded sr={sr}, expected {sampling_rate}")
            if array.ndim > 1:
                array = np.mean(array, axis=1)
            return array
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass


def _transcribe_sync(
    file_bytes: bytes,
    language: str | None,
    task: str,
    chunk_length_s: float | None,
    stride_length_s: float | None,
    return_timestamps: bool,
) -> dict[str, Any]:
    sampling_rate = 16000
    audio_array = _decode_audio_array(file_bytes, sampling_rate=sampling_rate)

    generate_kwargs: dict[str, Any] = {}
    if language:
        generate_kwargs["language"] = language
    if task:
        generate_kwargs["task"] = task

    pipe_kwargs_base: dict[str, Any] = {
        "generate_kwargs": generate_kwargs,
        "return_timestamps": return_timestamps,
    }

    if chunk_length_s is None or chunk_length_s <= 0:
        with _PIPE_LOCK, torch.inference_mode():
            result = PIPE({"array": audio_array, "sampling_rate": sampling_rate}, **pipe_kwargs_base)
        chunks = result.get("chunks")
        return {
            "model_id": MODEL_ID,
            "device": DEVICE,
            "dtype": str(TORCH_DTYPE).replace("torch.", ""),
            "result": result,
            "chunking": {"mode": "pipeline", "chunk_length_s": None, "stride_length_s": None},
            "chunks": chunks,
        }

    stride = 0.0 if stride_length_s is None else float(stride_length_s)
    if stride < 0:
        raise ValueError("stride_length_s must be >= 0")
    if stride >= float(chunk_length_s):
        raise ValueError("stride_length_s must be < chunk_length_s")

    chunk_samples = int(float(chunk_length_s) * sampling_rate)
    stride_samples = int(stride * sampling_rate)
    step = max(1, chunk_samples - stride_samples)

    out_chunks: list[dict[str, Any]] = []
    out_text_parts: list[str] = []

    with _PIPE_LOCK, torch.inference_mode():
        for start in range(0, len(audio_array), step):
            end = min(start + chunk_samples, len(audio_array))
            piece = audio_array[start:end]
            offset_s = start / sampling_rate

            piece_result = PIPE({"array": piece, "sampling_rate": sampling_rate}, **pipe_kwargs_base)
            piece_text = (piece_result.get("text") or "").strip()
            if piece_text:
                out_text_parts.append(piece_text)

            piece_chunks = piece_result.get("chunks") if return_timestamps else None
            if isinstance(piece_chunks, list):
                for ch in piece_chunks:
                    ts = ch.get("timestamp")
                    if isinstance(ts, (list, tuple)) and len(ts) == 2:
                        ch = dict(ch)
                        ch["timestamp"] = [
                            (offset_s + float(ts[0])) if ts[0] is not None else None,
                            (offset_s + float(ts[1])) if ts[1] is not None else None,
                        ]
                    out_chunks.append(ch)
            else:
                out_chunks.append(
                    {"timestamp": [offset_s, end / sampling_rate], "text": piece_result.get("text", "")}
                )

            if end >= len(audio_array):
                break

    result = {"text": " ".join(out_text_parts).strip()}
    if return_timestamps:
        result["chunks"] = out_chunks

    return {
        "model_id": MODEL_ID,
        "device": DEVICE,
        "dtype": str(TORCH_DTYPE).replace("torch.", ""),
        "result": result,
        "chunking": {"mode": "manual", "chunk_length_s": float(chunk_length_s), "stride_length_s": stride},
    }


@app.get("/health")
def health():
    return {"ok": True, "model_id": MODEL_ID, "device": DEVICE}


@app.get("/", include_in_schema=False)
def root():
    return {"ok": True}


@app.post("/v1/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    task: str = Form(default="transcribe"),
    chunk_length_s: float | None = Form(default=30.0),
    stride_length_s: float | None = Form(default=5.0),
    return_timestamps: bool = Form(default=RETURN_TIMESTAMPS_DEFAULT),
):
    if task not in {"transcribe", "translate"}:
        raise HTTPException(status_code=400, detail="task must be transcribe or translate")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="empty upload")

    payload = await anyio.to_thread.run_sync(
        _transcribe_sync,
        file_bytes,
        language,
        task,
        chunk_length_s,
        stride_length_s,
        return_timestamps,
    )
    return JSONResponse(payload)
