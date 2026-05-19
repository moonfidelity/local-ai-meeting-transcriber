from typing import Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel

ALLOWED_LANGUAGES = ("de", "en")


class Transcriber:
    def __init__(self, model_size: str = "medium", device: str = "cpu", compute_type: str = "int8"):
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def _restricted_detect(self, audio: np.ndarray) -> str:
        """Detect language but only allow ALLOWED_LANGUAGES.

        Uses faster-whisper's internal detect_language and picks the best of
        the allowed candidates by probability.
        """
        try:
            _, _, all_probs = self.model.detect_language(audio)
        except Exception:
            return "en"
        # all_probs is a list of dicts or (lang, prob) — handle both.
        scored = []
        for item in all_probs:
            if isinstance(item, dict):
                lang = item.get("language")
                prob = item.get("language_probability", 0.0)
            else:
                lang, prob = item[0], item[1]
            if lang in ALLOWED_LANGUAGES:
                scored.append((lang, prob))
        if not scored:
            return "en"
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0][0]

    def transcribe_array(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        beam_size: int = 1,
    ) -> Tuple[str, str]:
        if language is None:
            language = self._restricted_detect(audio)
        segments, info = self.model.transcribe(
            audio,
            beam_size=beam_size,
            vad_filter=True,
            language=language,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return text, language
