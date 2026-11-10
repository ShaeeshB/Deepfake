"""Local LLM / VLM wrappers on llama.cpp (llama-cpp-python), JSON-schema constrained decoding, greedy, fixed seed."""
import base64, os, gc, json
from pathlib import Path

import cv2
import numpy as np

MODELS = Path("models/llm")
_cache = {}


def _free(key):
    """Only one local model sits in VRAM at a time (6 GB budget): drop the other before loading."""
    if key in _cache:
        _cache.pop(key).close(); gc.collect()


def llm():
    if "llm" not in _cache:
        _free("vlm")
        from llama_cpp import Llama
        _cache["llm"] = Llama(model_path=str(MODELS / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"), n_ctx=4096, n_threads=6,
                              n_gpu_layers=-1, seed=0, verbose=False)
    return _cache["llm"]


def chat_json(system: str, user: str, schema: dict, max_tokens=400):
    r = llm().create_chat_completion(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                     response_format={"type": "json_object", "schema": schema}, temperature=0.0, max_tokens=max_tokens)
    return json.loads(r["choices"][0]["message"]["content"])


VLMS = {"qwen3vl-4b": ("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-F16.gguf", "MTMDChatHandler"),
        "qwen2.5vl-3b": ("Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-F16.gguf", "Qwen25VLChatHandler")}


def vlm_name():
    """DEEPFAKE_VLM selects the model; by default Qwen3-VL-4B when its files are in models/llm/, else Qwen2.5-VL-3B."""
    want = os.environ.get("DEEPFAKE_VLM")
    if want: return want
    return "qwen3vl-4b" if all((MODELS / f).exists() for f in VLMS["qwen3vl-4b"][:2]) else "qwen2.5vl-3b"


def vlm():
    if "vlm" not in _cache:
        _free("llm")
        from llama_cpp import Llama
        import llama_cpp.llama_chat_format as cf
        weights, proj, handler = VLMS[vlm_name()]

        class Handler(getattr(cf, handler)):
            """The image encoder's default warm-up reserves ~4.9 GB for a 1288x1288 dummy image, which does not fit next to the
            language model on a 6 GB GPU; the failed reservation then segfaults on the first real image. Keyframes are 256x256
            (64-81 image tokens), so skip the warm-up and cap the image size: encoding of our frames is unchanged."""
            def _init_mtmd_context(self, model):
                mod = self._mtmd_cpp; default = mod.mtmd_context_params_default
                def params():
                    c = default(); c.warmup = False; c.image_max_tokens = 256; return c
                mod.mtmd_context_params_default = params
                try: super()._init_mtmd_context(model)
                finally: mod.mtmd_context_params_default = default

        h = Handler(clip_model_path=str(MODELS / proj), verbose=False)
        _cache["vlm"] = Llama(model_path=str(MODELS / weights), chat_handler=h, n_ctx=4096, n_threads=6, n_gpu_layers=-1, seed=0, verbose=False)
    return _cache["vlm"]


def data_uri(img_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()
