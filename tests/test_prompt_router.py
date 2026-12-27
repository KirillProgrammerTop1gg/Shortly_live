import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import prompt_router as router
from demo import compress
from prompt_router import MODELS, Decision, choose, route, task_by_jev, task_by_rules, text_kind

UNIFORM = "\n".join(
    f"Керівник проєкту «Назва-{i}» — Іван. Команда проєкту «Назва-{i}» працює в місті Луцьк. "
    f"Бюджет проєкту «Назва-{i}» становить {i} тис. грн." for i in range(20))


class PromptRouterTest(unittest.TestCase):
    def test_table_never_shortens_tasks_that_need_every_condition(self):
        for model in MODELS.values():
            for text in router.TEXTS:
                self.assertEqual(choose("conditions", text, model)[0], "none")
                self.assertNotIn("bm25", choose("reasoning", text, model)[0])

    def test_model_changes_the_method(self):
        self.assertEqual(choose("fact", "mixed", MODELS["Qwen3.5 9B"])[0], "bm25")
        self.assertEqual(choose("fact", "mixed", MODELS["Qwen2.5 14B"])[0], "translate+bm25")
        self.assertEqual(choose("reasoning", "coherent", MODELS["Llama 3.2 3B"])[0], "translate")

    def test_loss_must_be_allowed_on_coherent_texts(self):
        model = MODELS["Qwen3.5 9B"]
        self.assertEqual(choose("fact", "coherent", model)[0], "none")
        self.assertEqual(choose("fact", "coherent", model, allow_loss=True)[0], "bm25")

    def test_rules(self):
        self.assertEqual(task_by_rules("Довгий текст.", "Хто заснував місто?"), "fact")
        self.assertEqual(task_by_rules("Склад.", "Випиши всі товари, крім чаю."), "conditions")
        self.assertEqual(task_by_rules("```python\nx = 1\n```", "Яке значення x?"), "reasoning")

    def test_uniform_text(self):
        self.assertEqual(text_kind(UNIFORM), "uniform")
        self.assertEqual(route(UNIFORM, "Хто керівник проєкту «Назва-3»?").method, "bm25")
        self.assertEqual(text_kind("Коротке речення."), "coherent")

    def test_jev_gets_only_the_beginning_of_the_text(self):
        reply = {"answers": {"kind": {"type": "choice", "choice": "conditions"}}}
        with patch.object(router, "post", return_value=reply) as post:
            self.assertEqual(task_by_jev("key")("а" * 5000, "Питання?"), "conditions")
        payload = post.call_args.args[1]
        self.assertLess(len(json.dumps(payload["state"], ensure_ascii=False)), 700)
        self.assertEqual(set(payload["questions"]["kind"]["criteria"]), set(router.TASKS))

    def test_compress_keeps_the_needed_sentence(self):
        decision = Decision("fact", "uniform", "bm25", "")
        prompt = compress(UNIFORM, "Який бюджет проєкту «Назва-7»?", decision,
                          lambda text: len(text.split()))
        self.assertIn("Бюджет проєкту «Назва-7»", prompt)
        self.assertLess(len(prompt), len(UNIFORM))


if __name__ == "__main__":
    unittest.main()
