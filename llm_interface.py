"""Data model for LLM request/response payloads."""

from __future__ import annotations

import os
from dataclasses import dataclass
from google import genai


@dataclass
class LLMRequest:
	"""Represents a request to an LLM and its resulting response."""

	api_connection_url: str
	llm_prompt: str
	api_key: str | None = None
	llm_response: str | None = None

	def set_api_connection_url(self, url: str) -> None:
		self.api_connection_url = url

	def set_api_key(self, api_key: str | None) -> None:
		self.api_key = api_key

	def set_llm_prompt(self, prompt: str) -> None:
		self.llm_prompt = prompt

	def call_llm(self, timeout: float | None = None) -> str:
		"""Call the LLM API and store the response text."""

		return self.llm_response


@dataclass
class Gemini(LLMRequest):
	"""LLMRequest adapter for Google Gemini models."""

	def call_llm(self, timeout: float | None = None) -> str:
		"""Call the Google model and store the response text."""

		if self.api_key:
			os.environ["GOOGLE_API_KEY"] = self.api_key

		client = genai.Client()

		try:
			response = client.models.generate_content(
				model=self.api_connection_url,
				contents=self.llm_prompt,
			)
		except Exception as exc:
			raise RuntimeError(
				"Failed to contact Google model. Check your GOOGLE_API_KEY and network "
				"connectivity."
			) from exc

		generated_text = (response.text or "").strip()
		if not generated_text:
			raise RuntimeError("Google model returned an empty response.")

		self.llm_response = generated_text
		return generated_text


