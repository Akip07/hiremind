#!/usr/bin/env python3
"""Orchestrate ATS matching and local LLM summarization."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib import error, request
import logging
from key import set_google_api_key # remove if you're pulling the project from github

from ats_matcher import ATSMatcher

logger = logging.getLogger(__name__)


DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3:8b"


def read_text_file(file_path: str | Path) -> str:
	"""Read a UTF-8 text file and return its contents."""

	return Path(file_path).read_text(encoding="utf-8")


def build_summary_prompt(
	resume_text: str,
	offer_text: str,
	metrics: dict[str, Any],
) -> str:
	"""Build the prompt sent to the local LLM."""

	metrics_json = json.dumps(metrics, indent=2, ensure_ascii=False)
	return (
		"You are an ATS reviewer designed to help candidates. Use only the provided resume, job offer, and metrics. "
		"Do not invent qualifications or requirements that are not present in the input. "
		"\n\n"
		"Write a single short paragraph covering overall fit, strengths, and gaps. "
		"Do not use headings, lists, or bullet points. "
		"Do not include any metric values or numbers from the metrics. "
		"Do not mention metric names directly.\n\n"
		"Guidelines:\n"
		"- Make the response as concise as possible while covering all important points.\n"
		"- Do not divide the response into sections or use bullet points. Write in natural paragraphs.\n"
		"- Do not list the values of the metrics, only focus on the insights derived from them.\n"
		"- Refer to the user as 'you'. Don't use third person.\n"
		"- Return plain text, no markdown.\n"
		"- Do not include ending phrases like 'I hope this helps' or 'Good luck'.\n"
		"- Provide practical insights for the candidate on how to improve their chances.\n\n"
		"Metrics explanation:\n"
		"- job_keywords: Normalized unique keywords extracted from the filtered job offer text.\n"
		"- resume_keywords: Normalized unique keywords extracted from the resume text.\n"
		"- job_phrases: Normalized unique multi-word phrases extracted from the filtered job offer text.\n"
		"- resume_phrases: Normalized unique multi-word phrases extracted from the resume text.\n"
		"- section_scores: Coverage per resume section against all job keywords (0.0 to 1.0 per section).\n"
		"- matched_keywords: Job keywords considered matched in resume (exact or fuzzy).\n"
		"- exact_matched_keywords: Matched job keywords with exact string equality after normalization.\n"
		"- fuzzy_matched_keywords: Matched job keywords found via fuzzy matching above configured threshold.\n"
		"- matched_phrases: Job phrases considered matched in resume (exact or fuzzy).\n"
		"- missing_keywords: Job keywords not matched in resume.\n"
		"- coverage_score: Keyword-only coverage ratio: matched job keywords / total job keywords.\n"
		"- weighted_score: Combined weighted score for keywords + phrase families; phrase contribution is scaled by phrase_weight.\n"
		"- total_weighted_section_score: Weighted average of section scores using section_weights.\n"
		"- phrase_match_score: Phrase match score rewards contiguous multi-word skills; computed on phrase n-grams.\n"
		"- fuzzy_confidence: Average similarity of the matched job keywords against their best resume match.\n"
		"- required_years: Detected minimum required years of experience from job text, if present.\n"
		"- resume_years_evidence: Resume experience evidence in years, inferred from explicit claims and/or date ranges.\n"
		"- experience_fit_score: Seniority alignment score: min(resume_years_evidence / required_years, 1.0); None when required years is unavailable.\n"
		f"Resume:\n{resume_text}\n\n"
		f"Job offer:\n{offer_text}\n\n"
		f"ATS metrics:\n{metrics_json}\n"
	)


def _contains_forbidden_formatting(text: str) -> bool:
	if re.search(r"^\s*[-*]\s+", text, flags=re.MULTILINE):
		return True
	if re.search(r"^\s*#+\s+", text, flags=re.MULTILINE):
		return True
	if re.search(r"\*\*.+?\*\*", text):
		return True
	if "\n" in text.strip():
		return True
	return False


def _contains_metric_names(text: str) -> bool:
	metric_names = {
		"job_keywords",
		"resume_keywords",
		"job_phrases",
		"resume_phrases",
		"section_scores",
		"matched_keywords",
		"exact_matched_keywords",
		"fuzzy_matched_keywords",
		"matched_phrases",
		"missing_keywords",
		"coverage_score",
		"weighted_score",
		"total_weighted_section_score",
		"phrase_match_score",
		"fuzzy_confidence",
		"required_years",
		"resume_years_evidence",
		"experience_fit_score",
	}
	text_lower = text.lower()
	return any(name in text_lower for name in metric_names)


def _violates_response_rules(text: str) -> bool:
	return (
		_contains_forbidden_formatting(text)
		or _contains_metric_names(text)
	)


def summarize_with_ollama(
	prompt: str,
	model: str = DEFAULT_MODEL,
	ollama_url: str = DEFAULT_OLLAMA_URL,
) -> str:
	"""Send a prompt to a local Ollama instance and return plain text response."""

	def _send(prompt_text: str) -> str:
		payload = json.dumps(
			{
				"model": model,
				"prompt": prompt_text,
				"stream": False,
			}
		).encode("utf-8")

		http_request = request.Request(
			ollama_url,
			data=payload,
			headers={"Content-Type": "application/json"},
			method="POST",
		)
		logger.info("Sending request to Ollama")
		try:
			with request.urlopen(http_request) as response:
				response_payload = json.loads(response.read().decode("utf-8"))
		except error.URLError as exc:
			raise RuntimeError(
				"Failed to contact Ollama. Make sure the Ollama server is running "
				f"and accessible at {ollama_url}."
			) from exc

		generated_text = response_payload.get("response", "")
		if not generated_text:
			raise RuntimeError("Ollama returned an empty response.")

		return generated_text.strip()

	initial_response = _send(prompt)
	if not _violates_response_rules(initial_response):
		return initial_response
	
	logger.warning("LLM response violated output rules. Retrying...")

	correction_prompt = (
		"Your previous response violated the output rules. "
		"Rewrite it as a single paragraph of plain text. "
		"No headings, no lists, no bullets, no markdown, and no metric names. "
		"Provide only the corrected paragraph.\n\n"
		f"Previous response:\n{initial_response}\n"
	)
	corrected_response = _send(correction_prompt)
	# if _violates_response_rules(corrected_response):
	# 	raise RuntimeError("LLM response still violated output rules after retry.")

	return corrected_response


def analyze_resume_and_offer(
	resume_file: str | Path,
	offer_file: str | Path,
	model: str = DEFAULT_MODEL,
	ollama_url: str = DEFAULT_OLLAMA_URL,
) -> tuple[dict[str, Any], str]:
	"""Run ATS matching on two text files and summarize the result with Ollama."""
	
	logger.info('Reading files')
	resume_text = read_text_file(resume_file)
	offer_text = read_text_file(offer_file)

	logger.info('Running ATS matcher')
	matcher = ATSMatcher()
	match_result = matcher.match(resume_text=resume_text, job_text=offer_text)
	metrics = asdict(match_result)
	metrics.pop("missing_phrases", None)

	logger.info('Building prompt')
	prompt = build_summary_prompt(resume_text, offer_text, metrics)
	logger.info('Running LLM summarization')
	summary = summarize_with_ollama(prompt, model=model, ollama_url=ollama_url)
	return metrics, summary


def main() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(levelname)s %(name)s: %(message)s",
	)
	resume_file = "resume.txt"
	offer_file = "offer.txt"
	model = DEFAULT_MODEL
	ollama_url = DEFAULT_OLLAMA_URL

	metrics, summary = analyze_resume_and_offer(
		resume_file,
		offer_file,
		model=model,
		ollama_url=ollama_url,
	)

	response_path = Path("response.txt")
	response_path.write_text(summary + "\n", encoding="utf-8")


if __name__ == "__main__":
	set_google_api_key()
	main()
