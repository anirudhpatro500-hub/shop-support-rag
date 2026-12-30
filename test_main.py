import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from main import build_prompt, read_knowledge_base, split_into_chunks, stable_id


class ChunkingTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(split_into_chunks("return policy is 30 days"), ["return policy is 30 days"])

    def test_long_text_splits(self):
        chunks = split_into_chunks(" ".join(["word"] * 1000), chunk_size=300)
        self.assertGreaterEqual(len(chunks), 3)

    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(split_into_chunks("   "), [])


class KnowledgeBaseTests(unittest.TestCase):
    def test_reads_text_files_with_source(self):
        with TemporaryDirectory() as tmp:
            Path(tmp, "returns.txt").write_text("Returns within 30 days.", encoding="utf-8")
            chunks = read_knowledge_base(Path(tmp))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["source"], "returns.txt")

    def test_missing_directory_raises(self):
        with self.assertRaises(RuntimeError):
            read_knowledge_base(Path("does-not-exist-xyz"))


class PromptTests(unittest.TestCase):
    def test_prompt_contains_context_and_question(self):
        prompt = build_prompt("What is the return policy?", ["Returns within 30 days."])
        self.assertIn("Returns within 30 days.", prompt)
        self.assertIn("What is the return policy?", prompt)

    def test_stable_id_is_deterministic(self):
        self.assertEqual(stable_id("a.txt", 0, "hello"), stable_id("a.txt", 0, "hello"))
        self.assertNotEqual(stable_id("a.txt", 0, "hello"), stable_id("a.txt", 1, "hello"))


if __name__ == "__main__":
    unittest.main()
