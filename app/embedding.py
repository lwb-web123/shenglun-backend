# -*- coding: utf-8 -*-
"""向量语义检索模块：基于 OpenAI 兼容的 Embedding 接口（默认硅基流动 BAAI/bge-m3）。

设计要点：
1. 纯 Python 实现余弦相似度，不依赖 numpy / torch，适配 512MB 小内存云实例；
2. 向量结果落盘缓存，重启后无需重复调用接口，省钱省时；
3. 任何异常（无 key、超时、限流）一律返回 None，由调用方降级到 TF-IDF，保证服务不中断。
"""
import hashlib
import json
import logging
import math
import os

import requests

logger = logging.getLogger(__name__)

_data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_cache_file = os.path.join(_data_dir, "kb_embeddings.json")

_vector_cache = {}
_dimension = 0
_batch_size = 16


def _api_key() -> str:
    try:
        from flask import current_app
        return (current_app.config.get("EMBEDDING_API_KEY") or "").strip()
    except Exception:
        return (os.getenv("EMBEDDING_API_KEY") or "").strip()


def _base_url() -> str:
    try:
        from flask import current_app
        url = current_app.config.get("EMBEDDING_BASE_URL") or ""
    except Exception:
        url = os.getenv("EMBEDDING_BASE_URL") or ""
    return (url or "https://api.siliconflow.cn/v1").rstrip("/")


def _model() -> str:
    try:
        from flask import current_app
        name = current_app.config.get("EMBEDDING_MODEL") or ""
    except Exception:
        name = os.getenv("EMBEDDING_MODEL") or ""
    return name or "BAAI/bge-m3"


def is_enabled() -> bool:
    """是否具备向量检索能力（配置了 key 即视为启用）。"""
    return bool(_api_key())


def _text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _load_cache():
    global _vector_cache, _dimension
    if _vector_cache:
        return
    if not os.path.exists(_cache_file):
        return
    try:
        with open(_cache_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        _vector_cache = payload.get("vectors", {})
        _dimension = int(payload.get("dimension", 0))
        logger.info("已加载向量缓存: %d 条", len(_vector_cache))
    except (json.JSONDecodeError, OSError, ValueError):
        _vector_cache = {}
        _dimension = 0


def _save_cache():
    if not _vector_cache:
        return
    try:
        os.makedirs(_data_dir, exist_ok=True)
        with open(_cache_file, "w", encoding="utf-8") as f:
            json.dump({"dimension": _dimension, "vectors": _vector_cache}, f)
    except OSError as err:
        logger.warning("向量缓存写入失败: %s", err)


def _request_embeddings(texts: list):
    """调用一次接口，失败返回 None。"""
    key = _api_key()
    if not key:
        return None
    url = _base_url() + "/embeddings"
    payload = {"model": _model(), "input": texts, "encoding_format": "float"}
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    timeout = 30
    try:
        from flask import current_app
        timeout = int(current_app.config.get("EMBEDDING_TIMEOUT") or 30)
    except Exception:
        pass
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            logger.warning("Embedding 接口返回 %s: %s", resp.status_code, resp.text[:120])
            return None
        data = resp.json()
        rows = data.get("data") or []
        if not rows:
            return None
        ordered = sorted(rows, key=lambda r: r.get("index", 0))
        return [r.get("embedding") for r in ordered]
    except Exception as err:
        logger.warning("Embedding 接口调用失败: %s", err)
        return None


def embed_texts(texts: list):
    """批量取向量，命中缓存则跳过请求。全失败返回 None。"""
    global _dimension
    if not texts or not is_enabled():
        return None
    _load_cache()

    result = [None] * len(texts)
    missing_idx = []
    missing_text = []
    for i, text in enumerate(texts):
        cached = _vector_cache.get(_text_hash(text))
        if cached:
            result[i] = cached
        else:
            missing_idx.append(i)
            missing_text.append(text)

    if missing_text:
        vectors = []
        for start in range(0, len(missing_text), _batch_size):
            chunk = missing_text[start:start + _batch_size]
            got = _request_embeddings(chunk)
            if got is None or len(got) != len(chunk):
                logger.warning("向量化失败，放弃本批 %d 条", len(chunk))
                return None
            vectors.extend(got)
        for offset, vec in enumerate(vectors):
            idx = missing_idx[offset]
            if not vec:
                return None
            result[idx] = vec
            _vector_cache[_text_hash(missing_text[offset])] = vec
            _dimension = len(vec)
        _save_cache()

    if any(v is None for v in result):
        return None
    return result


def cosine(a: list, b: list) -> float:
    """纯 Python 余弦相似度，不引入 numpy。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def get_stats() -> dict:
    _load_cache()
    return {
        "enabled": is_enabled(),
        "model": _model(),
        "cached_vectors": len(_vector_cache),
        "dimension": _dimension,
    }