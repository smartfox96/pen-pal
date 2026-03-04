"""
Ember Scoring Module — Per-dimension child interaction analysis

Design principles:
  1. One LLM call per dimension → no conflation between scores
  2. Each prompt has a detailed rubric + calibration examples → consistent scoring
  3. Chain-of-thought required before scoring → forces evidence-based judgment
  4. Confidence level per score → flag uncertain results for human review
  5. Every call logged with full reasoning → future fine-tuning training data

Dimensions scored (1-10):
  - curiosity   — how curious/questioning is the child
  - creativity  — how imaginative/original is the response
  - empathy     — how caring/emotionally aware
  - confidence  — how open/assertive in self-expression
  - humor       — how playful/funny

Also extracted (no scoring):
  - topics, mood, highlight

Usage:
    from scoring import score_interaction
    result = await score_interaction(anthropic_client, child_text, ember_text)
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger("ember.scoring")

LLM_MODEL = "claude-sonnet-4-20250514"


# ─── Result types ───────────────────────────────────────────────────────────

@dataclass
class DimensionResult:
    dimension: str
    score: object
    confidence: str
    reasoning: str
    raw_llm_response: str


@dataclass
class ScoringResult:
    curiosity_score: int = 5
    curiosity_confidence: str = "medium"
    creativity_score: int = 5
    creativity_confidence: str = "medium"
    empathy_score: int = 5
    empathy_confidence: str = "medium"
    confidence_score: int = 5
    confidence_confidence: str = "medium"
    humor_score: int = 5
    humor_confidence: str = "medium"
    mood: str = "neutral"
    topics: list = field(default_factory=list)
    highlight: Optional[str] = None
    summary: str = ""
    logs: list = field(default_factory=list)

    def to_db_dict(self) -> dict:
        return {
            "curiosity_score": self.curiosity_score,
            "curiosity_confidence": self.curiosity_confidence,
            "creativity_score": self.creativity_score,
            "creativity_confidence": self.creativity_confidence,
            "empathy_score": self.empathy_score,
            "empathy_confidence": self.empathy_confidence,
            "confidence_score": self.confidence_score,
            "confidence_confidence": self.confidence_confidence,
            "humor_score": self.humor_score,
            "humor_confidence": self.humor_confidence,
            "mood": self.mood,
            "topics": self.topics,
            "highlight": self.highlight,
        }


# ─── Rubric prompts ─────────────────────────────────────────────────────────

CONTEXT_BLOCK = """\
Context: Ember is a baby dragon pen pal writing letters to a child aged 6-10.
The child has just replied to Ember's letter — either by talking (voice message)
or by drawing a picture (described in text). Score the CHILD's response only.
The scale is 1-10 for all dimensions."""

CURIOSITY_PROMPT = """\
{context}

TASK: Score the child's CURIOSITY level on a 1-10 scale.

RUBRIC:
1-2 — No curiosity. "Ok" / "Yeah" / "I don't know." Completely passive.
3-4 — Low curiosity. Answers Ember's question but adds nothing. "Rain."
5-6 — Moderate curiosity. Gives a decent answer, maybe one personal detail. "I like rain because we jump in puddles."
7-8 — High curiosity. Asks Ember questions back, wonders about things, makes connections. "Do dragons play in rain too? I wonder if dragon rain is hot!"
9-10 — Extraordinary curiosity. Multiple questions, theories, wants to explore deeply. "But wait, if you breathe fire AND it rains, does the rain turn to steam? That would be like a dragon sauna!"

CALIBRATION:
- "yeah" → 1, high confidence
- "I drew a sun" → 4, medium confidence
- "I like playing with my dog! His name is Max and he's really fluffy. Do dragons have pets?" → 7, high confidence
- "Oh wow! If you flew above the clouds, could you see the whole Earth? And do your wings get tired? I have SO many questions!!" → 9, high confidence

NOW SCORE:
Ember said: "{ember_text}"
Child replied: "{child_text}"

Respond in this exact format:
EVIDENCE: <quote specific words/patterns>
REASONING: <explain score>
SCORE: <1-10>
CONFIDENCE: <high/medium/low>"""

CREATIVITY_PROMPT = """\
{context}

TASK: Score the child's CREATIVITY level on a 1-10 scale.

RUBRIC:
1-2 — No creativity. Repeats what Ember said or gives a one-word answer.
3-4 — Basic. Correct but generic response, textbook-like.
5-6 — Personal. Uses their own words, adds a personal story or example.
7-8 — Imaginative. Uses metaphors, analogies, invents scenarios, tells a story.
9-10 — Highly original. Surprises you — invents something, makes unexpected connections, creates a narrative.

For drawings: assess based on the image description.
- Generic shapes/scribbles → 3-4
- Recognizable scene with detail → 5-6
- Creative scene with narrative elements → 7-8
- Highly inventive/unusual/surprising → 9-10

NOW SCORE:
Ember said: "{ember_text}"
Child replied: "{child_text}"

EVIDENCE: <creative elements found>
REASONING: <explain score>
SCORE: <1-10>
CONFIDENCE: <high/medium/low>"""

EMPATHY_PROMPT = """\
{context}

TASK: Score the child's EMPATHY level on a 1-10 scale.

RUBRIC:
1-2 — No empathy shown. Ignores Ember's feelings or situation entirely.
3-4 — Minimal. Responds but doesn't acknowledge Ember as a being with feelings.
5-6 — Some empathy. Acknowledges Ember in a friendly way. "That sounds cool, Ember!"
7-8 — Caring. Shows concern for Ember, asks how Ember feels, offers comfort. "Don't be scared, Ember! Flying is fun once you try it!"
9-10 — Deep empathy. Truly connects emotionally, shares feelings, comforts, relates to Ember's experience. "I know what it's like to be nervous about new things. When I started school I was so scared but then I made friends and it was okay!"

NOW SCORE:
Ember said: "{ember_text}"
Child replied: "{child_text}"

EVIDENCE: <empathetic language/actions>
REASONING: <explain score>
SCORE: <1-10>
CONFIDENCE: <high/medium/low>"""

CONFIDENCE_PROMPT = """\
{context}

TASK: Score the child's CONFIDENCE in self-expression on a 1-10 scale.

RUBRIC:
1-2 — Very hesitant. Barely says anything. "um... I think... maybe?"
3-4 — Shy. Short responses, hedging language. "I guess I like school."
5-6 — Comfortable. Speaks normally, shares opinions. "I really like pizza!"
7-8 — Assertive. Strong opinions, elaborates freely, uses exclamations. "Oh I LOVE dinosaurs! Let me tell you about the T-Rex!"
9-10 — Extremely confident. Takes charge of conversation, teaches Ember things, uses authoritative language. "Okay Ember, listen up! I'm going to explain EVERYTHING about how volcanoes work!"

NOW SCORE:
Ember said: "{ember_text}"
Child replied: "{child_text}"

EVIDENCE: <confidence indicators>
REASONING: <explain score>
SCORE: <1-10>
CONFIDENCE: <high/medium/low>"""

HUMOR_PROMPT = """\
{context}

TASK: Score the child's HUMOR / playfulness on a 1-10 scale.

RUBRIC:
1-2 — No humor at all. Completely serious or minimal response.
3-4 — Slightly playful. Maybe one light moment but mostly serious.
5-6 — Playful. Makes a joke or teases Ember lightly. "Haha dragons are so silly!"
7-8 — Very funny. Intentional jokes, wordplay, silly scenarios. "Maybe YOUR fire breath is just really spicy burps!!"
9-10 — Comedy gold. Multiple jokes, creative humor, makes the interaction hilarious.

Note: Children's humor includes potty humor, silly sounds, teasing, exaggeration, absurdity. All valid!

NOW SCORE:
Ember said: "{ember_text}"
Child replied: "{child_text}"

EVIDENCE: <humor elements>
REASONING: <explain score>
SCORE: <1-10>
CONFIDENCE: <high/medium/low>"""

CONTENT_EXTRACTION_PROMPT = """\
{context}

TASK: Extract factual content from this exchange. No scoring.

Ember said: "{ember_text}"
Child replied: "{child_text}"

Return ONLY valid JSON (no markdown fences):
{{
  "topics": ["lowercase topics discussed, e.g. rain, dragons, school, dogs"],
  "mood": "one of: excited, happy, curious, neutral, shy, confused, silly, bored",
  "highlight": "A moment worth showing parents — a great quote, funny moment, or touching response. null if routine.",
  "summary": "One sentence summary of what the child communicated."
}}"""


# ─── LLM call helper ────────────────────────────────────────────────────────

async def _call_llm(client, prompt: str) -> str:
    resp = await client.messages.create(
        model=LLM_MODEL,
        max_tokens=300,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()


def _parse_score(raw: str, default: int = 5) -> int:
    match = re.search(r'SCORE:\s*(\d+)', raw, re.IGNORECASE)
    if match:
        return max(1, min(10, int(match.group(1))))
    return default


def _parse_field(raw: str, key: str, default: str = "") -> str:
    match = re.search(rf'{key}:\s*(.+)', raw, re.IGNORECASE)
    return match.group(1).strip() if match else default


# ─── Per-dimension scoring ──────────────────────────────────────────────────

async def _score_dimension(client, prompt_template, dimension, child_text, ember_text):
    prompt = prompt_template.format(
        context=CONTEXT_BLOCK, child_text=child_text, ember_text=ember_text
    )
    raw = await _call_llm(client, prompt)
    return DimensionResult(
        dimension=dimension,
        score=_parse_score(raw),
        confidence=_parse_field(raw, "CONFIDENCE", "medium").lower(),
        reasoning=_parse_field(raw, "REASONING"),
        raw_llm_response=raw,
    )


async def _extract_content(client, child_text, ember_text) -> dict:
    prompt = CONTENT_EXTRACTION_PROMPT.format(
        context=CONTEXT_BLOCK, child_text=child_text, ember_text=ember_text
    )
    raw = await _call_llm(client, prompt)
    try:
        raw = re.sub(r'^```json\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)
        data = json.loads(raw)
        topics = data.get("topics", [])
        logger.info(f"Content extraction OK — topics: {topics}, mood: {data.get('mood')}")
        return {
            "topics": topics,
            "mood": data.get("mood", "neutral"),
            "highlight": data.get("highlight"),
            "summary": data.get("summary", ""),
        }
    except (json.JSONDecodeError, KeyError) as e:
        logger.error(f"Content extraction parse error: {e} | raw LLM output: {raw[:300]}")
        return {"topics": [], "mood": "neutral", "highlight": None, "summary": ""}


# ─── Main scoring function ──────────────────────────────────────────────────

async def score_interaction(
    anthropic_client,
    child_text: str,
    ember_text: str,
) -> ScoringResult:
    """
    Score a child's reply across all dimensions in parallel.
    Total wall-clock = slowest single call (~1-2s), not the sum.
    """

    results = await asyncio.gather(
        _score_dimension(anthropic_client, CURIOSITY_PROMPT, "curiosity", child_text, ember_text),
        _score_dimension(anthropic_client, CREATIVITY_PROMPT, "creativity", child_text, ember_text),
        _score_dimension(anthropic_client, EMPATHY_PROMPT, "empathy", child_text, ember_text),
        _score_dimension(anthropic_client, CONFIDENCE_PROMPT, "confidence", child_text, ember_text),
        _score_dimension(anthropic_client, HUMOR_PROMPT, "humor", child_text, ember_text),
        _extract_content(anthropic_client, child_text, ember_text),
        return_exceptions=True,
    )

    curiosity = results[0] if isinstance(results[0], DimensionResult) else None
    creativity = results[1] if isinstance(results[1], DimensionResult) else None
    empathy = results[2] if isinstance(results[2], DimensionResult) else None
    confidence = results[3] if isinstance(results[3], DimensionResult) else None
    humor = results[4] if isinstance(results[4], DimensionResult) else None
    content = results[5] if isinstance(results[5], dict) else {}

    # Log if content extraction itself threw an exception
    if isinstance(results[5], Exception):
        logger.error(f"Content extraction raised exception: {results[5]}")
    elif not isinstance(results[5], dict):
        logger.error(f"Content extraction returned unexpected type: {type(results[5])}")

    # Collect logs
    logs = []
    for r in results[:5]:
        if isinstance(r, DimensionResult):
            logs.append({
                "dimension": r.dimension,
                "score": str(r.score),
                "confidence": r.confidence,
                "reasoning": r.reasoning,
                "raw_llm_response": r.raw_llm_response,
                "child_text": child_text,
                "ember_text": ember_text,
            })
        elif isinstance(r, Exception):
            logger.error(f"Scoring dimension failed: {r}")

    result = ScoringResult(
        curiosity_score=curiosity.score if curiosity else 5,
        curiosity_confidence=curiosity.confidence if curiosity else "low",
        creativity_score=creativity.score if creativity else 5,
        creativity_confidence=creativity.confidence if creativity else "low",
        empathy_score=empathy.score if empathy else 5,
        empathy_confidence=empathy.confidence if empathy else "low",
        confidence_score=confidence.score if confidence else 5,
        confidence_confidence=confidence.confidence if confidence else "low",
        humor_score=humor.score if humor else 5,
        humor_confidence=humor.confidence if humor else "low",
        mood=content.get("mood", "neutral"),
        topics=content.get("topics", []),
        highlight=content.get("highlight"),
        summary=content.get("summary", ""),
        logs=logs,
    )

    logger.info(
        f"Scoring: curiosity={result.curiosity_score} creativity={result.creativity_score} "
        f"empathy={result.empathy_score} confidence={result.confidence_score} "
        f"humor={result.humor_score} mood={result.mood}"
    )

    return result
