"""Data model for LLM request/response payloads."""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib import error, request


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


