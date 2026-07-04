import unittest

from app.services.polish import _is_safe_polish


class PolishGuardTest(unittest.TestCase):
    def test_rejects_answer_to_asr_request(self):
        raw = "帮我查一下 React 的最新版本。"
        answered = "React 的最新版本是 19.2.0。"

        self.assertFalse(_is_safe_polish(raw, answered))

    def test_rejects_answer_to_short_query_fragment(self):
        raw = "React 最新版本"
        answered = "React 的最新版本是 19.2.0。"

        self.assertFalse(_is_safe_polish(raw, answered))

    def test_rejects_english_answer_to_asr_request(self):
        raw = "can you search React latest version"
        answered = "The latest version is React 19.2.0."

        self.assertFalse(_is_safe_polish(raw, answered))

    def test_rejects_sentence_initial_english_answer(self):
        raw = "React latest version"
        answered = "Latest version is React 19.2.0."

        self.assertFalse(_is_safe_polish(raw, answered))

    def test_rejects_chinese_answer_with_wei(self):
        raw = "React 最新版本"
        answered = "React 最新版本为 19.2.0。"

        self.assertFalse(_is_safe_polish(raw, answered))

    def test_rejects_short_query_answer_without_answer_marker(self):
        raw = "React 最新版本"
        answered = "React 最新版本 19.2.0。"

        self.assertFalse(_is_safe_polish(raw, answered))

    def test_allows_command_text_correction(self):
        raw = "把这个数据库的表单导出来。"
        corrected = "把这个数据库的表导出来。"

        self.assertTrue(_is_safe_polish(raw, corrected))

    def test_allows_common_word_with_request_marker_substring(self):
        raw = "请假一天"
        corrected = "请一天假。"

        self.assertTrue(_is_safe_polish(raw, corrected))

    def test_allows_punctuation_polish(self):
        raw = "我觉得这个方案不太行需要再想想"
        corrected = "我觉得这个方案不太行，需要再想想。"

        self.assertTrue(_is_safe_polish(raw, corrected))

    def test_rejects_colloquial_sentence_rewrite(self):
        raw = "发现小孩子们真的是很好玩啊"
        rewritten = "小孩子真的很有趣。"

        self.assertFalse(_is_safe_polish(raw, rewritten))

    def test_allows_colloquial_sentence_punctuation_only(self):
        raw = "发现小孩子们真的是很好玩啊"
        corrected = "发现小孩子们真的是很好玩啊。"

        self.assertTrue(_is_safe_polish(raw, corrected))

    def test_rejects_question_rewrite_that_drops_uncertainty(self):
        raw = "不知道你喜不喜欢这样的天气呢?那你平时喜欢什么样的天气?"
        rewritten = "你喜欢什么样的天气呢？你平时喜欢什么样的天气？"

        self.assertFalse(_is_safe_polish(raw, rewritten))

    def test_allows_question_punctuation_without_semantic_rewrite(self):
        raw = "不知道你喜不喜欢这样的天气呢?那你平时喜欢什么样的天气?"
        corrected = "不知道你喜不喜欢这样的天气呢？那你平时喜欢什么样的天气？"

        self.assertTrue(_is_safe_polish(raw, corrected))

    def test_rejects_declarative_uncertainty_removal(self):
        raw = "我可能晚点到"
        rewritten = "我会晚点到。"

        self.assertFalse(_is_safe_polish(raw, rewritten))

    def test_rejects_empty_output(self):
        self.assertFalse(_is_safe_polish("今天天气不错。", ""))


if __name__ == "__main__":
    unittest.main()
