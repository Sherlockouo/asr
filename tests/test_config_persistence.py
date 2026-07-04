import tempfile
import unittest
from pathlib import Path

from app import main


class ConfigPersistenceTest(unittest.TestCase):
    def test_persist_asr_config_updates_env_without_dropping_existing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_path = main.ENV_PATH
            try:
                env_path = Path(tmp) / ".env"
                env_path.write_text(
                    "# existing\n"
                    "DEEPSEEK_API_KEY=sk-test\n"
                    "ASR_ENGINE=openai-asr\n"
                    "ASR_MODEL=Qwen/Qwen3-ASR-0.6B\n"
                    "ASR_API_BASE_URL=http://127.0.0.1:8000/v1\n",
                    encoding="utf-8",
                )
                main.ENV_PATH = env_path

                main._persist_asr_config(
                    {
                        "engine": "openai-asr",
                        "model": "Qwen/Qwen3-ASR-1.7B",
                        "base_url": "http://127.0.0.1:8000/v1",
                    }
                )

                content = env_path.read_text(encoding="utf-8")
                self.assertIn("# existing", content)
                self.assertIn("DEEPSEEK_API_KEY=sk-test", content)
                self.assertIn("ASR_ENGINE=openai-asr", content)
                self.assertIn("ASR_MODEL=Qwen/Qwen3-ASR-1.7B", content)
            finally:
                main.ENV_PATH = old_path


if __name__ == "__main__":
    unittest.main()
