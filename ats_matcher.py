#!/usr/bin/env python3
"""
Simple ATS keyword matcher.

Given a resume extract and a job offer (plain text), this script:
1. Extracts normalized keywords from each text
2. Matches overlapping keywords
3. Returns a weighted score and useful diagnostics

Usage examples:
  python ats_matcher.py --resume-file resume.txt --job-file job.txt
  python ats_matcher.py --resume-text "Python SQL Tableau" --job-text "Python AWS SQL"
"""

from __future__ import annotations

import argparse
import re
from difflib import SequenceMatcher
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


DEFAULT_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "you",
    "your",
    "we",
    "our",
    "their",
    "this",
    "these",
    "those",
    "using",
    "used",
    "experience",
    "years",
    "year",
    "role",
    "job",
    "candidate",
    "required",
    "preferred",
    "plus",
    "need",
    "needs",
    "seeking",
    "seeks",
    "looking",
    "ability",
    "abilities",
    "knowledge",
    "including",
    "include",
    "responsibilities",
    "responsibility",
    "qualification",
    "qualifications",
    "must",
    "should",
}


@dataclass
class MatchResult:
    job_keywords: list[str]
    resume_keywords: list[str]
    matched_keywords: list[str]
    exact_matched_keywords: list[str]
    fuzzy_matched_keywords: list[str]
    missing_keywords: list[str]
    coverage_score: float
    weighted_score: float
    # Average similarity of the matched job keywords against their best resume match.
    # This is a match-quality signal, not a probability or a relevance score.
    fuzzy_confidence: float


class ATSMatcher:
    def __init__(
        self,
        stopwords: Iterable[str] | None = None,
        min_token_length: int = 2,
        fuzzy_match_threshold: float = 0.84,
    ):
        self.stopwords = set(stopwords or DEFAULT_STOPWORDS)
        self.min_token_length = min_token_length
        self.fuzzy_match_threshold = fuzzy_match_threshold

    def _tokenize(self, text: str) -> list[str]:
        # Keep tokens like c++, c#, node.js, react.js as single tokens where possible.
        lowered = text.lower()
        raw_tokens = re.findall(r"[a-z0-9]+(?:[.+#-][a-z0-9]+)*", lowered)
        return [
            token
            for token in raw_tokens
            if len(token) >= self.min_token_length and token not in self.stopwords
        ]

    def _keywords_with_weights(self, text: str) -> Counter[str]:
        tokens = self._tokenize(text)
        return Counter(tokens)

    def _token_similarity(self, left: str, right: str) -> float:
        return SequenceMatcher(None, left, right).ratio()

    def _keywords_match(self, job_keyword: str, resume_keyword: str) -> bool:
        if job_keyword == resume_keyword:
            return True

        if len(job_keyword) < 4 or len(resume_keyword) < 4:
            return False

        similarity = self._token_similarity(job_keyword, resume_keyword)
        return similarity >= self.fuzzy_match_threshold

    def _best_keyword_similarity(
        self, job_keyword: str, resume_keywords: list[str]
    ) -> float:
        best_similarity = 0.0

        for resume_keyword in resume_keywords:
            if job_keyword == resume_keyword:
                return 1.0

            if len(job_keyword) < 4 or len(resume_keyword) < 4:
                continue

            best_similarity = max(
                best_similarity,
                self._token_similarity(job_keyword, resume_keyword),
            )

        return best_similarity

    def match(self, resume_text: str, job_text: str) -> MatchResult:
        job_counter = self._keywords_with_weights(job_text)
        resume_counter = self._keywords_with_weights(resume_text)

        job_keywords = sorted(job_counter.keys())
        resume_keywords = sorted(resume_counter.keys())

        matched = []
        exact_matched = []
        fuzzy_matched = []

        for job_keyword in job_keywords:
            best_similarity = self._best_keyword_similarity(job_keyword, resume_keywords)
            if best_similarity < self.fuzzy_match_threshold:
                continue

            matched.append(job_keyword)
            if best_similarity == 1.0:
                exact_matched.append(job_keyword)
            else:
                fuzzy_matched.append(job_keyword)

        matched = sorted(set(matched))
        exact_matched = sorted(set(exact_matched))
        fuzzy_matched = sorted(set(fuzzy_matched))
        missing = sorted(set(job_keywords) - set(matched))

        # Coverage: fraction of job keywords that appear in resume.
        coverage_score = (
            len(matched) / len(job_keywords) if job_keywords else 0.0
        )

        # Weighted score: how much job keyword frequency is covered in resume.
        total_weight = sum(job_counter.values())
        matched_weight = sum(job_counter[k] for k in matched)
        weighted_score = (matched_weight / total_weight) if total_weight else 0.0

        # Confidence is the mean similarity of each matched job keyword to its closest
        # resume keyword. Exact matches contribute 1.0; fuzzy matches contribute a value
        # between the threshold and 1.0.
        matched_confidences = [
            self._best_keyword_similarity(job_keyword, resume_keywords)
            for job_keyword in matched
        ]
        fuzzy_confidence = (
            sum(matched_confidences) / len(matched_confidences)
            if matched_confidences
            else 0.0
        )

        return MatchResult(
            job_keywords=job_keywords,
            resume_keywords=resume_keywords,
            matched_keywords=matched,
            exact_matched_keywords=exact_matched,
            fuzzy_matched_keywords=fuzzy_matched,
            missing_keywords=missing,
            coverage_score=coverage_score,
            weighted_score=weighted_score,
            fuzzy_confidence=fuzzy_confidence,
        )


def _read_text_arg(file_path: str | None, inline_text: str | None, label: str) -> str:
    if file_path:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    if inline_text:
        return inline_text
    raise ValueError(f"Provide either --{label}-file or --{label}-text")


def _format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Match keywords between resume extract and job offer text."
    )
    parser.add_argument("--resume-file", type=str, help="Path to resume text file")
    parser.add_argument("--resume-text", type=str, help="Resume text inline")
    parser.add_argument("--job-file", type=str, help="Path to job offer text file")
    parser.add_argument("--job-text", type=str, help="Job offer text inline")

    args = parser.parse_args()

    resume_text = _read_text_arg(args.resume_file, args.resume_text, "resume")
    job_text = _read_text_arg(args.job_file, args.job_text, "job")

    matcher = ATSMatcher()
    result = matcher.match(resume_text=resume_text, job_text=job_text)

    print("=== ATS Keyword Matching Result ===")
    print(f"Coverage score: {_format_percent(result.coverage_score)}")
    print(f"Weighted score: {_format_percent(result.weighted_score)}")
    print(f"Fuzzy confidence: {_format_percent(result.fuzzy_confidence)}")
    print()

    print(f"Job keywords ({len(result.job_keywords)}):")
    print(", ".join(result.job_keywords) if result.job_keywords else "None")
    print()

    print(f"Matched keywords ({len(result.matched_keywords)}):")
    print(", ".join(result.matched_keywords) if result.matched_keywords else "None")
    print()

    print(f"Exact matched keywords ({len(result.exact_matched_keywords)}):")
    print(
        ", ".join(result.exact_matched_keywords)
        if result.exact_matched_keywords
        else "None"
    )
    print()

    print(f"Fuzzy matched keywords ({len(result.fuzzy_matched_keywords)}):")
    print(
        ", ".join(result.fuzzy_matched_keywords)
        if result.fuzzy_matched_keywords
        else "None"
    )
    print()

    print(f"Missing keywords ({len(result.missing_keywords)}):")
    print(", ".join(result.missing_keywords) if result.missing_keywords else "None")


if __name__ == "__main__":
    run_cli()
