"""재정렬 모델 (bge-reranker-v2-m3, ONNX int8, CPU).

임베딩은 질문·문서를 따로 좌표로 바꿔 거리를 재지만, 재정렬 모델은 (질문, 문서)를 한 번에 읽고 점수를 매긴다.
느린 대신 정확해서 후보 몇 개(rerank_candidates)에만 쓴다. torch 없이 onnxruntime + tokenizers 로만 돈다.
모델 파일은 처음 한 번 Hugging Face 에서 받아 HF_HOME(PVC)에 둔다. 못 받으면 재정렬 없이 검색한다.
"""

from __future__ import annotations

import logging

from .config import settings

log = logging.getLogger("aicore.rerank")


class Reranker:
    def __init__(self) -> None:
        self.ready = False
        self.error = ""

    def load(self) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
            import tokenizers
            from huggingface_hub import hf_hub_download

            model = hf_hub_download(settings.rerank_repo, settings.rerank_file)
            tok = tokenizers.Tokenizer.from_file(hf_hub_download(settings.rerank_repo, "tokenizer.json")).compile()
            pad = tok.token_to_id("<pad>")
            self._np = np
            self._tok = tok
            self._pad = tokenizers.Padding(pad_id=pad, pad_token="<pad>")
            self._trunc = tokenizers.Truncation(settings.rerank_max_tokens)  # 질문은 짧아서 사실상 문서 쪽이 잘린다
            self._sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
            self._inputs = {i.name for i in self._sess.get_inputs()}
            self.ready, self.error = True, ""
            log.info("재정렬 모델 준비됨: %s/%s", settings.rerank_repo, settings.rerank_file)
        except Exception as e:  # noqa: BLE001
            self.ready, self.error = False, f"{type(e).__name__}: {e}"
            log.warning("재정렬 모델을 못 올려 재정렬 없이 검색합니다: %s", self.error)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """점수(로짓). 높을수록 관련 있음."""
        np = self._np
        enc = self._tok.encode_batch([(query, t) for t in texts], padding=self._pad, truncation=self._trunc)
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        return self._sess.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0].reshape(-1).tolist()
