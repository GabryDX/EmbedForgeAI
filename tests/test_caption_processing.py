import unittest

try:
    from src.logic.step4_create_captions import replace_caption_word
    DEPS_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    replace_caption_word = None
    DEPS_AVAILABLE = False


class TestCaptionProcessing(unittest.TestCase):
    def setUp(self):
        if not DEPS_AVAILABLE:
            self.skipTest("Transformers/torch not installed in current environment")
    def test_replace_caption_word_case_insensitive(self):
        text = "A Man standing in front of a building, another man walking"
        result = replace_caption_word(
            text,
            replace_word="man",
            replace_token="<my_token>",
            case_sensitive=False,
        )
        self.assertEqual(result, "A <my_token> standing in front of a building, another <my_token> walking")

    def test_replace_caption_word_case_sensitive(self):
        text = "A Man standing in front of a building, another man walking"
        result = replace_caption_word(
            text,
            replace_word="man",
            replace_token="<my_token>",
            case_sensitive=True,
        )
        self.assertEqual(result, "A Man standing in front of a building, another <my_token> walking")

    def test_replace_caption_whole_word_boundary(self):
        # "man" should not replace inside "woman" or "manipulation"
        text = "A woman holding a manual about mangoes, with a man"
        result = replace_caption_word(
            text,
            replace_word="man",
            replace_token="<my_token>",
            case_sensitive=False,
        )
        self.assertEqual(result, "A woman holding a manual about mangoes, with a <my_token>")

    def test_replace_caption_empty_or_none(self):
        self.assertEqual(replace_caption_word("", "man", "<token>"), "")
        self.assertEqual(replace_caption_word("some text", None, "<token>"), "some text")
        self.assertEqual(replace_caption_word("some text", "man", None), "some text")


if __name__ == "__main__":
    unittest.main()
