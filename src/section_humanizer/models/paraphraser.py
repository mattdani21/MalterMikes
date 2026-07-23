"""T5 / GPT-2 paraphraser wrappers with hierarchical context injection."""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

from section_humanizer.models.device import pipeline_device, resolve_torch_device

logger = logging.getLogger("section_humanizer")


class Paraphraser:
    def __init__(
        self,
        model_name: str = "humarin/chatgpt_paraphraser_on_T5_base",
        *,
        use_gpt2: bool = False,
        gpt2_model: str = "gpt2",
        device: int = -1,
        max_input_length: int = 256,
        max_output_length: int = 256,
    ):
        self.model_name = model_name
        self.use_gpt2 = use_gpt2
        self.gpt2_model = gpt2_model
        self.device = device
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length

        self._tokenizer = None
        self._model = None
        self._gpt2_pipe = None

    def _ensure_t5(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading paraphraser: %s", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        torch_device = resolve_torch_device(self.device)
        if torch_device != "cpu":
            self._model = self._model.to(torch_device)
        self._model.eval()

    def _ensure_gpt2(self) -> None:
        if self._gpt2_pipe is not None:
            return
        logger.info("Loading GPT-2 paraphraser: %s", self.gpt2_model)
        tokenizer = AutoTokenizer.from_pretrained(self.gpt2_model)
        model = AutoModelForCausalLM.from_pretrained(self.gpt2_model)
        torch_device = resolve_torch_device(self.device)
        if torch_device != "cpu":
            model = model.to(torch_device)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self._gpt2_pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=pipeline_device(self.device),
        )

    def paraphrase(
        self,
        text: str,
        *,
        context: str = "",
        num_return_sequences: int = 5,
        temperature: float = 1.2,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> List[str]:
        if not text.strip():
            return [text]
        if self.use_gpt2:
            return self._paraphrase_gpt2(text, num_return_sequences=num_return_sequences)
        return self._paraphrase_t5(
            text,
            context=context,
            num_return_sequences=num_return_sequences,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    def _paraphrase_t5(
        self,
        text: str,
        *,
        context: str,
        num_return_sequences: int,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> List[str]:
        self._ensure_t5()
        assert self._tokenizer is not None and self._model is not None

        if context:
            input_text = f"paraphrase: {context}{text}</s>"
        else:
            input_text = f"paraphrase: {text}</s>"

        inputs = self._tokenizer.encode(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length,
        )
        torch_device = resolve_torch_device(self.device)
        inputs = inputs.to(torch_device)

        with torch.no_grad():
            outputs = self._model.generate(
                inputs,
                max_length=self.max_output_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                num_return_sequences=num_return_sequences,
            )
        return [self._tokenizer.decode(o, skip_special_tokens=True) for o in outputs]

    def _paraphrase_gpt2(self, text: str, *, num_return_sequences: int) -> List[str]:
        self._ensure_gpt2()
        assert self._gpt2_pipe is not None
        prompt = (
            "Rewrite the following text in a highly natural, conversational tone:\n\n"
            f"Original: {text}\n\nRewritten:"
        )
        tokenizer = self._gpt2_pipe.tokenizer
        prompt_ids = tokenizer.encode(prompt, truncation=True, max_length=512)
        max_new_tokens = min(120, max(32, len(text.split()) + 40))

        results = self._gpt2_pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_return_sequences,
            temperature=0.9,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            truncation=True,
        )
        paraphrases: List[str] = []
        for r in results:
            generated = r["generated_text"]
            if "Rewritten:" in generated:
                rewritten = generated.split("Rewritten:")[-1].strip()
                paraphrases.append(rewritten or text)
            else:
                # Strip the prompt prefix if present
                paraphrases.append(generated[len(prompt) :].strip() or generated)
        return paraphrases
