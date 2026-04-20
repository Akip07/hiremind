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
from datetime import date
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
    # Normalized unique keywords extracted from the filtered job offer text.
    job_keywords: list[str]
    # Normalized unique keywords extracted from the resume text.
    resume_keywords: list[str]
    # Normalized unique multi-word phrases extracted from the filtered job offer text.
    job_phrases: list[str]
    # Normalized unique multi-word phrases extracted from the resume text.
    resume_phrases: list[str]
    # Coverage per resume section against all job keywords (0.0 to 1.0 per section).
    section_scores: dict[str, float]
    # Job keywords considered matched in resume (exact or fuzzy).
    matched_keywords: list[str]
    # Matched job keywords with exact string equality after normalization.
    exact_matched_keywords: list[str]
    # Matched job keywords found via fuzzy matching above configured threshold.
    fuzzy_matched_keywords: list[str]
    # Job phrases considered matched in resume (exact or fuzzy).
    matched_phrases: list[str]
    # Job keywords not matched in resume.
    missing_keywords: list[str]
    # Job phrases not matched in resume.
    missing_phrases: list[str]
    # Keyword-only coverage ratio: matched job keywords / total job keywords.
    coverage_score: float
    # Combined weighted score for keywords + phrase families.
    # Phrase contribution is scaled by phrase_weight.
    weighted_score: float
    # Weighted average of section scores using section_weights.
    total_weighted_section_score: float
    # Phrase match score rewards contiguous multi-word skills more than isolated tokens.
    # It is computed on phrase n-grams, so phrases like "data processing" or
    # "transaction monitoring" can contribute more than single-word matches.
    phrase_match_score: float
    # Average similarity of the matched job keywords against their best resume match.
    # This is a match-quality signal, not a probability or a relevance score.
    fuzzy_confidence: float
    # Detected minimum required years of experience from job text, if present.
    required_years: float | None
    # Resume experience evidence in years, inferred from explicit claims and/or date ranges.
    resume_years_evidence: float
    # Seniority alignment score: min(resume_years_evidence / required_years, 1.0).
    # None when required_years is unavailable.
    experience_fit_score: float | None


class ATSMatcher:
    def __init__(
        self,
        stopwords: Iterable[str] | None = None,
        min_token_length: int = 2,
        fuzzy_match_threshold: float = 0.84,
        phrase_lengths: Iterable[int] | None = None,
        phrase_weight: float = 2.0,
        section_weights: dict[str, float] | None = None,
    ):
        self.stopwords = set(stopwords or DEFAULT_STOPWORDS)
        self.min_token_length = min_token_length
        self.fuzzy_match_threshold = fuzzy_match_threshold
        self.phrase_lengths = tuple(phrase_lengths or (2, 3))
        self.phrase_weight = phrase_weight
        self.section_weights = section_weights or {
            "Skills": 0.5,
            "Work Experience": 0.35,
            "Education": 0.15,
        }
        self.ignored_job_sections = {
            "we offer you",
            "what we have",
            "about us",
        }
        self.job_section_headings = {
            "what will you do",
            "your tasks",
            "your skills",
            "experience in",
            "nice to have",
            "we offer you",
            "what we have",
            "about us",
        }

    def _normalize_heading_text(self, heading: str) -> str:
        lowered = heading.strip().lower()
        lowered = re.sub(r"[^a-z0-9 ]+", "", lowered)
        lowered = re.sub(r"\s+", " ", lowered).strip()
        return lowered

    def _remove_ignored_job_sections(self, text: str) -> str:
        # Ignore employer-info sections that are usually not candidate requirements.
        kept_lines: list[str] = []
        in_ignored_section = False

        for raw_line in text.splitlines():
            line = raw_line.strip()
            normalized_heading = self._normalize_heading_text(line.rstrip(":"))

            if normalized_heading in self.ignored_job_sections:
                in_ignored_section = True
                continue

            if normalized_heading in self.job_section_headings and normalized_heading not in self.ignored_job_sections:
                in_ignored_section = False

            if not in_ignored_section:
                kept_lines.append(raw_line)

        return "\n".join(kept_lines)

    def _tokenize(self, text: str) -> list[str]:
        # Normalize text into ATS-friendly tokens.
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

    def _phrase_ngrams(self, tokens: list[str]) -> Counter[str]:
        # Build contiguous multi-word phrases (n-grams) for phrase-level matching.
        phrases: Counter[str] = Counter()

        for phrase_length in self.phrase_lengths:
            if phrase_length < 2 or len(tokens) < phrase_length:
                continue

            for index in range(len(tokens) - phrase_length + 1):
                phrase = " ".join(tokens[index : index + phrase_length])
                phrases[phrase] += 1

        return phrases

    def _phrases_with_weights(self, text: str) -> Counter[str]:
        tokens = self._tokenize(text)
        return self._phrase_ngrams(tokens)

    def _extract_sections(self, text: str) -> dict[str, str]:
        # Parse common resume headings and capture text for the scored sections.
        known_headings = {
            "profile": None,
            "languages": None,
            "skills": "Skills",
            "interests": None,
            "work experience": "Work Experience",
            "education": "Education",
            "certificates": None,
        }

        sections = {section_name: [] for section_name in self.section_weights}
        current_section: str | None = None

        for raw_line in text.splitlines():
            line = raw_line.strip()
            normalized = line.rstrip(":").lower()

            if normalized in known_headings:
                current_section = known_headings[normalized]
                continue

            if current_section in sections and line:
                sections[current_section].append(line)

        return {section: "\n".join(lines) for section, lines in sections.items()}

    def _phrase_length(self, phrase: str) -> int:
        return len(phrase.split())

    def _phrase_family_key(self, phrase: str) -> str:
        # Group similar phrase variants by their leading concept tokens.
        tokens = phrase.split()
        if len(tokens) >= 2:
            return " ".join(tokens[:2])
        return phrase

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
        # Use the best available resume token as the representative similarity.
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

    def _best_phrase_similarity(self, job_phrase: str, resume_phrases: list[str]) -> float:
        # Phrase matching uses the same best-candidate strategy as token matching.
        best_similarity = 0.0

        for resume_phrase in resume_phrases:
            if job_phrase == resume_phrase:
                return 1.0

            best_similarity = max(
                best_similarity,
                self._token_similarity(job_phrase, resume_phrase),
            )

        return best_similarity

    def _extract_required_years(self, text: str) -> float | None:
        normalized = text.lower().replace("–", "-").replace("—", "-")
        patterns = [
            r"(?:minimum|min\.?|at\s+least|over|more\s+than)\s*(\d+(?:\.\d+)?)\s*(?:-\s*\d+(?:\.\d+)?)?\s*\+?\s*years?",
            r"(\d+(?:\.\d+)?)\s*(?:-\s*\d+(?:\.\d+)?)?\s*\+?\s*years?\s+of\s+(?:commercial\s+)?experience",
            r"(\d+(?:\.\d+)?)\s*\+?\s*years?(?:\s+of)?\s+experience",
        ]

        detected_requirements: list[float] = []
        for pattern in patterns:
            for match in re.finditer(pattern, normalized):
                detected_requirements.append(float(match.group(1)))

        if not detected_requirements:
            return None

        return max(detected_requirements)

    def _sum_work_date_range_years(self, work_experience_text: str) -> float:
        # Estimate experience from work date intervals like 07/2024 - Present.
        ranges: list[tuple[int, int]] = []
        today = date.today()
        current_month_index = (today.year * 12) + (today.month - 1)

        date_pattern = re.compile(
            r"(\d{1,2})/(\d{4})\s*[–—-]\s*(?:(\d{1,2})/(\d{4})|(present))",
            re.IGNORECASE,
        )

        for match in date_pattern.finditer(work_experience_text):
            start_month = int(match.group(1))
            start_year = int(match.group(2))
            end_month_text = match.group(3)
            end_year_text = match.group(4)
            is_present = bool(match.group(5))

            if not (1 <= start_month <= 12):
                continue

            start_index = (start_year * 12) + (start_month - 1)
            if is_present:
                end_index_inclusive = current_month_index
            else:
                end_month = int(end_month_text)
                end_year = int(end_year_text)
                if not (1 <= end_month <= 12):
                    continue
                end_index_inclusive = (end_year * 12) + (end_month - 1)

            if end_index_inclusive < start_index:
                continue

            ranges.append((start_index, end_index_inclusive + 1))

        if not ranges:
            return 0.0

        ranges.sort()
        merged_ranges: list[tuple[int, int]] = []
        for start_index, end_exclusive in ranges:
            if not merged_ranges or start_index > merged_ranges[-1][1]:
                merged_ranges.append((start_index, end_exclusive))
            else:
                merged_ranges[-1] = (
                    merged_ranges[-1][0],
                    max(merged_ranges[-1][1], end_exclusive),
                )

        total_months = sum(end_exclusive - start_index for start_index, end_exclusive in merged_ranges)
        return total_months / 12.0

    def _extract_resume_years_evidence(
        self, resume_text: str, resume_sections: dict[str, str]
    ) -> float:
        normalized = resume_text.lower().replace("–", "-").replace("—", "-")
        explicit_year_mentions = [
            float(match.group(1))
            for match in re.finditer(
                r"(\d+(?:\.\d+)?)\s*\+?\s*years?(?:\s+of)?\s+experience",
                normalized,
            )
        ]
        max_explicit_years = max(explicit_year_mentions) if explicit_year_mentions else 0.0

        work_experience_text = resume_sections.get("Work Experience", "")
        estimated_work_years = self._sum_work_date_range_years(work_experience_text)

        return max(max_explicit_years, estimated_work_years)

    def match(self, resume_text: str, job_text: str) -> MatchResult:
        # Create token and phrase inventories for both documents.
        filtered_job_text = self._remove_ignored_job_sections(job_text)

        job_counter = self._keywords_with_weights(filtered_job_text)
        resume_counter = self._keywords_with_weights(resume_text)
        job_phrase_counter = self._phrases_with_weights(filtered_job_text)
        resume_phrase_counter = self._phrases_with_weights(resume_text)
        resume_sections = self._extract_sections(resume_text)

        required_years = self._extract_required_years(filtered_job_text)
        resume_years_evidence = self._extract_resume_years_evidence(
            resume_text,
            resume_sections,
        )
        experience_fit_score = (
            min(resume_years_evidence / required_years, 1.0)
            if required_years and required_years > 0
            else None
        )

        job_keywords = sorted(job_counter.keys())
        resume_keywords = sorted(resume_counter.keys())
        job_phrases = sorted(job_phrase_counter.keys())
        resume_phrases = sorted(resume_phrase_counter.keys())

        matched = []
        exact_matched = []
        fuzzy_matched = []

        # Classify job keywords into exact/fuzzy matches using the configured threshold.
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

        matched_phrases = []
        # Track phrase-level coverage separately from single-token keyword coverage.
        for job_phrase in job_phrases:
            if self._best_phrase_similarity(job_phrase, resume_phrases) >= self.fuzzy_match_threshold:
                matched_phrases.append(job_phrase)

        matched_phrases = sorted(set(matched_phrases))
        missing_phrases = sorted(set(job_phrases) - set(matched_phrases))

        section_scores: dict[str, float] = {}
        # Score each resume section against all job keywords, then combine by weights.
        for section_name, section_text in resume_sections.items():
            section_keywords = sorted(self._keywords_with_weights(section_text).keys())
            section_matches = sum(
                1
                for job_keyword in job_keywords
                if any(
                    self._keywords_match(job_keyword, section_keyword)
                    for section_keyword in section_keywords
                )
            )
            section_scores[section_name] = (
                section_matches / len(job_keywords) if job_keywords else 0.0
            )

        total_section_weight = sum(self.section_weights.values())
        total_weighted_section_score = (
            sum(
                self.section_weights[section_name] * section_scores.get(section_name, 0.0)
                for section_name in self.section_weights
            )
            / total_section_weight
            if total_section_weight
            else 0.0
        )

        # Coverage: fraction of job keywords that appear in resume.
        coverage_score = (
            len(matched) / len(job_keywords) if job_keywords else 0.0
        )

        # Weighted score: how much job keyword frequency is covered in resume.
        total_weight = sum(job_counter.values())
        matched_weight = sum(job_counter[k] for k in matched)
        phrase_families: dict[str, list[str]] = {}
        for phrase in job_phrases:
            family_key = self._phrase_family_key(phrase)
            phrase_families.setdefault(family_key, []).append(phrase)

        matched_phrase_families = {
            self._phrase_family_key(phrase) for phrase in matched_phrases
        }

        # Score phrase concepts once per family so many similar variants do not
        # over-penalize the resume. Longer phrases still carry more weight.
        family_weights = {
            family_key: max(self._phrase_length(phrase) for phrase in family_phrases)
            for family_key, family_phrases in phrase_families.items()
        }
        total_phrase_weight = sum(family_weights.values())
        matched_phrase_weight = sum(
            family_weights[family_key] for family_key in matched_phrase_families
        )
        weighted_score = (
            (matched_weight + (self.phrase_weight * matched_phrase_weight))
            / (total_weight + (self.phrase_weight * total_phrase_weight))
            if (total_weight + (self.phrase_weight * total_phrase_weight))
            else 0.0
        )

        # Phrase match score is separate so you can see how well the resume covers
        # multi-word skills without mixing it into the single-token keyword score.
        # Longer phrases contribute more than shorter ones.
        total_phrase_units = total_phrase_weight
        matched_phrase_units = matched_phrase_weight
        phrase_match_score = (
            matched_phrase_units / total_phrase_units if total_phrase_units else 0.0
        )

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
            job_phrases=job_phrases,
            resume_phrases=resume_phrases,
            section_scores=section_scores,
            matched_keywords=matched,
            exact_matched_keywords=exact_matched,
            fuzzy_matched_keywords=fuzzy_matched,
            matched_phrases=matched_phrases,
            missing_keywords=missing,
            missing_phrases=missing_phrases,
            coverage_score=coverage_score,
            weighted_score=weighted_score,
            total_weighted_section_score=total_weighted_section_score,
            phrase_match_score=phrase_match_score,
            fuzzy_confidence=fuzzy_confidence,
            required_years=required_years,
            resume_years_evidence=resume_years_evidence,
            experience_fit_score=experience_fit_score,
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
    print(
        f"Total weighted section score: {_format_percent(result.total_weighted_section_score)}"
    )
    print(f"Phrase match score: {_format_percent(result.phrase_match_score)}")
    print(f"Fuzzy confidence: {_format_percent(result.fuzzy_confidence)}")
    print(
        "Required years of experience: "
        f"{result.required_years:.1f}" if result.required_years is not None else "Required years of experience: N/A"
    )
    print(f"Resume years evidence: {result.resume_years_evidence:.1f}")
    print(
        "Experience-fit score: "
        f"{_format_percent(result.experience_fit_score)}"
        if result.experience_fit_score is not None
        else "Experience-fit score: N/A"
    )
    print()

    print("Section scores:")
    for section_name, score in result.section_scores.items():
        print(f"  {section_name}: {_format_percent(score)}")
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

    print(f"Matched phrases ({len(result.matched_phrases)}):")
    print(", ".join(result.matched_phrases) if result.matched_phrases else "None")
    print()

    print(f"Missing keywords ({len(result.missing_keywords)}):")
    print(", ".join(result.missing_keywords) if result.missing_keywords else "None")
    print()

    print(f"Missing phrases ({len(result.missing_phrases)}):")
    print(", ".join(result.missing_phrases) if result.missing_phrases else "None")


if __name__ == "__main__":
    run_cli()
