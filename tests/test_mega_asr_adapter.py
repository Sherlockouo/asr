import unittest

from app.services.asr.mega_asr_adapter import _extract_text


class MegaASRAdapterTest(unittest.TestCase):
    def test_extracts_plain_string(self):
        self.assertEqual(_extract_text("你好"), "你好")

    def test_extracts_text_from_dict(self):
        self.assertEqual(_extract_text({"text": "你好"}), "你好")

    def test_extracts_answer_fallback_from_dict(self):
        self.assertEqual(_extract_text({"answer": "hello"}), "hello")

    def test_extracts_text_list_from_route_result(self):
        self.assertEqual(_extract_text({"text": ["你好，", "世界。"]}), "你好，世界。")

    def test_rejects_unknown_result_shape(self):
        with self.assertRaises(ValueError):
            _extract_text({"segments": [{"text": "hello"}]})


if __name__ == "__main__":
    unittest.main()
