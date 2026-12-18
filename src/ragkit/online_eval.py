"""Online evaluation: judge faithfulness on a sample of live traffic, off the request path."""

from __future__ import annotations

import json
import random
import re
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import structlog

from .config import Settings
from .db import Database
from .metrics import ONLINE_EVALS, ONLINE_FAITHFULNESS, ONLINE_FAITHFULNESS_ROLLING
from .prompts import FAITHFULNESS_PROMPT
from .schemas import RAGResult

log = structlog.get_logger()


def parse_supported_flags(text: str) -> list[bool]:
    """Extract per-claim `supported` flags from the judge's (possibly noisy) JSON output."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return []
    claims = json.loads(match.group(0)).get("claims", [])
    return [bool(c.get("supported")) for c in claims if isinstance(c, dict)]


class OnlineEvaluator:
    def __init__(self, settings: Settings, llm, db: Database) -> None:
        self.settings, self.llm, self.db = settings, llm, db
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="online-eval")
        self._recent: deque[float] = deque(maxlen=50)
        self._lock = threading.Lock()

    def submit(self, result: RAGResult) -> bool:
        """Maybe schedule an eval for this result. Returns True if it was sampled."""
        if result.abstained or not result.contexts or not result.answer:
            return False
        if random.random() >= self.settings.online_eval_sample_rate:
            return False
        self._pool.submit(self._safe_run, result)
        return True

    def _safe_run(self, result: RAGResult) -> None:
        try:
            self.run(result)
        except Exception as exc:
            ONLINE_EVALS.labels("error").inc()
            log.warning("online_eval.failed", request_id=result.request_id, error=str(exc))

    def run(self, result: RAGResult) -> float | None:
        """Faithfulness = supported claims / total claims, judged by GROQ_JUDGE_MODEL."""
        prompt = FAITHFULNESS_PROMPT.replace("<<CONTEXT>>", "\n\n".join(result.contexts)).replace(
            "<<ANSWER>>", result.answer
        )
        out = self.llm.chat(
            [{"role": "user", "content": prompt}],
            model=self.settings.groq_judge_model,
            temperature=0,
            max_tokens=2000,
            use_cache=False,
        )
        flags = parse_supported_flags(out.text)
        if not flags:
            ONLINE_EVALS.labels("no_claims").inc()
            return None
        score = sum(flags) / len(flags)
        ONLINE_EVALS.labels("ok").inc()
        ONLINE_FAITHFULNESS.observe(score)
        with self._lock:
            self._recent.append(score)
            ONLINE_FAITHFULNESS_ROLLING.set(sum(self._recent) / len(self._recent))
        self.db.add_online_eval(
            result.request_id, "faithfulness", score, json.dumps({"claims": len(flags)})
        )
        level = "warning" if score < self.settings.online_faithfulness_alert else "info"
        getattr(log, level)(
            "online_eval.faithfulness",
            request_id=result.request_id,
            score=round(score, 3),
            claims=len(flags),
            below_threshold=score < self.settings.online_faithfulness_alert,
        )
        return score
