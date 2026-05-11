#!/usr/bin/env python3
"""Orchestrate ATS matching and LLM summarization."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any
import logging
from key import set_google_api_key # remove if you're pulling the project from github
from llm_interface import Gemini

from ats_matcher import ATSMatcher

logger = logging.getLogger(__name__)


DEFAULT_MODEL = "gemini-3-flash-preview"


def read_text_file(file_path: str | Path) -> str:
	"""Read a UTF-8 text file and return its contents."""

	return Path(file_path).read_text(encoding="utf-8")


def build_summary_prompt(
	resume_text: str,
	offer_text: str,
	metrics: dict[str, Any],
) -> str:
	"""Build the prompt sent to the LLM."""

	metrics_json = json.dumps(metrics, indent=2, ensure_ascii=False)
	return (
		"You are an ATS reviewer designed to help candidates. Use only the provided resume, job offer, and metrics. "
		"Do not invent qualifications or requirements that are not present in the input. "
		"\n\n"
		"Write a single paragraph covering overall fit, strengths, and gaps. "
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



def summarize_with_google(
	prompt: str,
	model: str = DEFAULT_MODEL,
) -> str:
	"""Send a prompt to a Google model and return plain text response."""

	def _send(prompt_text: str) -> str:
		logger.info("Sending request to Google model")
		request = Gemini(api_connection_url=model, llm_prompt=prompt_text)
		return request.call_llm()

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
) -> tuple[dict[str, Any], str]:
	"""Run ATS matching on two text files and summarize the result with Google."""
	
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
	summary = summarize_with_google(prompt, model=model)
	return metrics, summary


def main() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(levelname)s %(name)s: %(message)s",
	)
	resume_file = "resume.txt"
	offer_file = "offer.txt"
	model = DEFAULT_MODEL

	metrics, summary = analyze_resume_and_offer(
		resume_file,
		offer_file,
		model=model,
	)

	response_path = Path("response.txt")
	response_path.write_text(summary + "\n", encoding="utf-8")


if __name__ == "__main__":
	try:
		set_google_api_key()
	except Exception as exc:
		logger.error("set_google_api_key is a placeholder function. Please set your Google API key in the environment variable GOOGLE_API_KEY before running.")
		raise exc
	main()
