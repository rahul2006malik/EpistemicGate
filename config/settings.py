import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # ── Ollama API Keys ───────────────────────────────────────────
    OLLAMA_KEYS: list[str] = [
        k for k in [
            os.getenv("OLLAMA_KEY_1"),
            os.getenv("OLLAMA_KEY_2"),
            os.getenv("OLLAMA_KEY_3"),
            os.getenv("OLLAMA_KEY_4"),
            os.getenv("OLLAMA_KEY_5"),
        ]
        if k and not k.startswith("your_")
    ]

    # ── Ollama endpoints & models ─────────────────────────────────
    OLLAMA_HOST: str          = os.getenv("OLLAMA_HOST",          "https://ollama.com")
    OLLAMA_MODEL: str         = os.getenv("OLLAMA_MODEL",         "gpt-oss:120b-cloud")
    OLLAMA_EXTRACT_MODEL: str = os.getenv("OLLAMA_EXTRACT_MODEL", "gpt-oss:120b-cloud")
    OLLAMA_EVAL_MODEL: str    = os.getenv("OLLAMA_EVAL_MODEL",    "gpt-oss:120b-cloud")
    OLLAMA_JUDGE_MODEL: str   = os.getenv("OLLAMA_JUDGE_MODEL",   "gpt-oss:120b-cloud")

    # ── Database ──────────────────────────────────────────────────
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///data/runs.db")

    # ── Server ────────────────────────────────────────────────────
    BACKEND_HOST: str = os.getenv("BACKEND_HOST", "0.0.0.0")
    BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))

    # ── Pipeline ──────────────────────────────────────────────────
    MAX_AGENTS: int            = int(os.getenv("MAX_AGENTS", "7"))
    PIPELINE_TIMEOUT: int      = int(os.getenv("PIPELINE_TIMEOUT_SECONDS", "120"))
    LETHALITY_THRESHOLD: float = float(os.getenv("LETHALITY_THRESHOLD", "0.6"))
    SLEEP_BETWEEN_RUNS: float  = float(os.getenv("SLEEP_BETWEEN_RUNS", "1"))

    # ── Contradiction scoring ─────────────────────────────────────
    LEXICAL_THRESHOLD: float   = float(os.getenv("LEXICAL_OVERLAP_THRESHOLD",    "0.30"))
    SEMANTIC_THRESHOLD: float  = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.45"))

    # ── Derived helpers ───────────────────────────────────────────
    @property
    def has_api_keys(self) -> bool:
        """True if at least one valid Ollama key is configured."""
        return len(self.OLLAMA_KEYS) > 0

    @property
    def key_count(self) -> int:
        return len(self.OLLAMA_KEYS)

    def get_key(self, index: int) -> str:
        """Return key at *index* (wraps around if index exceeds key count)."""
        if not self.OLLAMA_KEYS:
            raise RuntimeError(
                "No Ollama API keys found. "
                "Set OLLAMA_KEY_1 … OLLAMA_KEY_5 in your .env file."
            )
        return self.OLLAMA_KEYS[index % len(self.OLLAMA_KEYS)]

    def __repr__(self) -> str:
        return (
            f"Settings("
            f"host={self.OLLAMA_HOST!r}, "
            f"model={self.OLLAMA_MODEL!r}, "
            f"keys={self.key_count}, "
            f"db={self.DATABASE_URL!r}, "
            f"lethality_threshold={self.LETHALITY_THRESHOLD}"
            f")"
        )


settings = Settings()
