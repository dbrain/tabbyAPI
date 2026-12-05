"""
Qwen4 prompts as its native chat encoder writes them: each data segment tokenized on its own with special tokens off,
the protocol between them with special tokens on. The fixture holds the ids of Qwen's reference tokenizer
(tiktoken, tokenization_qwen4.py) for each request; the request goes through the chat route's templating and the
container's encode. Needs the Qwen4 model's tokenizer: TABBY_TEST_QWEN4 names its directory.
"""

import asyncio
import json
import os
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from backends.exllamav3.model import ExllamaV3Container
from common.qwen4_encoding import Qwen4ChatEncoder
from common.templating import PromptTemplate
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.utils import chat_completion
from endpoints.OAI.utils.chat_completion import apply_chat_template

QWEN4 = pathlib.Path(
    os.environ.get(
        "TABBY_TEST_QWEN4",
        "/home/dbrain/dev/tinyfiddler/models/Qwen4-35B-A3B-exl3-4.17bpw-turboderp",
    )
)
CASES = json.loads(
    (pathlib.Path(__file__).parent / "fixtures" / "qwen4_native_ids.json").read_text()
)


@unittest.skipUnless((QWEN4 / "encoding_qwen4.py").exists(), "Qwen4 model directory not found")
class Qwen4ChatEncoderTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        from exllamav3 import Config, Tokenizer

        cls.tokenizer = Tokenizer.from_config(Config.from_directory(str(QWEN4)))
        cls.template = asyncio.run(PromptTemplate.from_file(QWEN4 / "chat_template"))

    def container(self, encoder=True):
        return SimpleNamespace(
            prompt_template=self.template,
            chat_encoder=Qwen4ChatEncoder(None) if encoder else None,
            tokenizer=self.tokenizer,
            use_vision=False,
            harmony=False,
            inkling=False,
            reasoning=True,
            template_vars_default={},
            template_vars_force={},
            hf_model=SimpleNamespace(add_bos_token=lambda: False),
            get_special_tokens=lambda *a, **k: {},
        )

    async def ids(self, case, container):
        kwargs = dict(case["kwargs"])
        request = {"messages": case["messages"], "add_generation_prompt": True, "template_vars": {}}
        if case["tools"]:
            request["tools"] = case["tools"]
        if "reasoning_effort" in kwargs:
            request["reasoning_effort"] = kwargs.pop("reasoning_effort")
        request["template_vars"].update(kwargs)
        with patch.object(chat_completion.model, "container", container):
            prompt, _ = await apply_chat_template(ChatCompletionRequest(**request))
        return ExllamaV3Container.encode_prompt(container, prompt, add_bos=False).flatten().tolist()

    async def test_ids_match_the_reference_encoder(self):
        container = self.container()
        for case in CASES:
            with self.subTest(case["name"]):
                self.assertEqual(await self.ids(case, container), case["ids"])

    async def test_jinja_template_differs_where_data_holds_control_strings(self):
        # Guards the test: the compatibility template does not get these right
        container = self.container(encoder=False)
        for name in (
            "inject_specials_in_user",
            "inject_specials_in_tool",
            "parallel_calls_reordered",
        ):
            case = next(c for c in CASES if c["name"] == name)
            with self.subTest(name):
                self.assertNotEqual(await self.ids(case, container), case["ids"])

    async def test_conflicting_thinking_settings_are_a_client_error(self):
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="high",
            template_vars={"enable_thinking": False},
        )
        with patch.object(chat_completion.model, "container", self.container()):
            with self.assertRaises(HTTPException) as caught:
                await apply_chat_template(request)
        self.assertEqual(caught.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
