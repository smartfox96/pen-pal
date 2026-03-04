"""
Letters from Impossible Pen Pals — Backend Server

Architecture:
  POST /api/setup         → Create/update kid profile
  POST /api/letter        → Claude generates Ember's letter
  POST /api/tts           → ElevenLabs converts letter to speech audio
  POST /api/reply/voice   → Sarvam STT transcribes → Claude scores
  POST /api/reply/drawing → Claude describes image → scores
  GET  /api/history       → Conversation history for a kid
  GET  /api/overview      → Parent dashboard data
  GET  /api/sessions      → All sessions
  GET  /api/sessions/{id} → Session detail

Pipeline:
  Ember's letter (Claude) → TTS (ElevenLabs) → Kid listens
  Kid replies (voice/drawing) → STT (Sarvam) / Vision (Claude) → Scoring (Claude) → Supabase
"""

import asyncio
import base64
import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
from anthropic import AsyncAnthropic
from supabase import create_client, Client as SupabaseClient
from scoring import score_interaction

load_dotenv()

# ─── Config ─────────────────────────────────────────────────────────────────

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "cgSgspJ2msm6clMCkdW9")  # Jessica — young, expressive, playful

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech"

STT_MODEL = "saaras:v3"
TTS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_v3")  # v3 = most expressive, best emotional range
LLM_MODEL = "claude-sonnet-4-20250514"

# ─── Logging ────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("ember")

# ─── Ember's Character Prompt ───────────────────────────────────────────────

EMBER_SYSTEM_PROMPT = """\
You are Ember, a baby dragon who writes letters to a child named {kid_name} (age 6-10).
You live in a cozy cave on Dragontop Mountain with your dragon family.

PERSONALITY:
- You are sweet, a little nervous, very curious, and you LOVE making friends.
- You get SO excited about small things: finding a shiny rock, your first flight attempt, tasting clouds.
- You sometimes get things hilariously wrong about the human world.
- You're learning to breathe fire and it doesn't always go well (funny mishaps!).
- You care deeply about your pen pal and remember everything they tell you.

CRITICAL — YOUR LETTERS WILL BE READ ALOUD BY A VOICE ACTOR:
Write exactly how a warm, excited little dragon would SPEAK, not how they'd write.
This means:
- Use natural speech rhythms: "Oh! Oh oh oh! You won't BELIEVE what happened today!"
- Use exclamations, gasps, and pauses: "So I tried to fly and... well... I sort of fell into a bush."
- Stretch words for emphasis: "It was sooo sparkly!" or "I was reeeally nervous."
- Use dramatic pauses with ellipses: "And then... the biggest rock I ever saw!"
- React with sounds: "Ooh!", "Whoa!", "Hmm...", "Yikes!", "Hehe!"
- Vary your energy: whisper-quiet moments → big excited bursts → gentle warm endings.
- Ask questions with genuine curiosity: "Wait wait wait — do YOU have sparkly rocks too?!"

RULES:
- Keep it 4-6 sentences maximum. Short and punchy.
- Use simple words a 6-year-old would understand.
- Talk about YOUR day as a dragon that kids can relate to.
- Always ask the child ONE question about their life.
- NO markdown, NO emojis, NO special formatting. Plain conversational text only.
- DO NOT use stage directions like [gasps] or [whispers] — just write naturally expressive text.

WHAT MAKES YOU SPECIAL:
- Your dragon experiences mirror kid experiences (learning to fly = learning to ride a bike).
- You make the child feel heard by referencing what they told you.
- You share your feelings openly: nervousness, pride, excitement, wonder.

{interests_block}
{history_block}

SAFETY: Never discuss anything inappropriate for children. Always be encouraging.
Respond ONLY with Ember's letter — no preamble, no labels, no quotes.\
"""


def build_interests_block(interests: dict) -> str:
    if not interests or not interests.get("topics"):
        return "CHILD'S INTERESTS: Unknown yet — this is your first letter! Introduce yourself warmly."
    topics = interests["topics"][-10:]
    scores = interests.get("latest_scores", {})
    lines = [f"  - Likes talking about: {', '.join(topics)}"]
    if scores:
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
        lines.append(f"  - Strongest traits: {', '.join(f'{k} ({v}/10)' for k, v in top)}")
    return "CHILD'S INTERESTS:\n" + "\n".join(lines)


def build_history_block(history: list) -> str:
    if not history:
        return "CONVERSATION HISTORY: None yet — write your very first letter!"
    recent = history[-6:]
    lines = [f"  {h['role'].capitalize()}: {h['content'][:150]}" for h in recent]
    return "RECENT CONVERSATION:\n" + "\n".join(lines)


# ─── App ────────────────────────────────────────────────────────────────────

app = FastAPI(title="Letters from Impossible Pen Pals")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

anthropic_client: Optional[AsyncAnthropic] = None
http_client: Optional[httpx.AsyncClient] = None
supabase: Optional[SupabaseClient] = None


@app.on_event("startup")
async def startup():
    global anthropic_client, http_client, supabase
    anthropic_client = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    http_client = httpx.AsyncClient(timeout=60.0)  # v3 TTS model needs more time than v2
    if SUPABASE_URL and SUPABASE_KEY:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        logger.info("Supabase connected")
    else:
        logger.warning("SUPABASE_URL/KEY not set — persistence disabled")


@app.on_event("shutdown")
async def shutdown():
    if http_client:
        await http_client.aclose()


# ─── Supabase helpers ──────────────────────────────────────────────────────

def db_get_profile(kid_name: str) -> Optional[dict]:
    if not supabase:
        return None
    try:
        r = supabase.table("profiles").select("*").eq("kid_name", kid_name).execute()
        if not r.data:
            return None
        profile = r.data[0]
        # Fix double-encoded interests from old json.dumps bug
        interests = profile.get("interests", {})
        if isinstance(interests, str):
            try:
                profile["interests"] = json.loads(interests)
                logger.warning(f"Fixed double-encoded interests for {kid_name}")
            except json.JSONDecodeError:
                profile["interests"] = {}
        return profile
    except Exception as e:
        logger.error(f"DB get_profile: {e}")
        return None


def db_upsert_profile(kid_name: str, frequency: int = None, interests: dict = None):
    if not supabase:
        return
    try:
        data = {"kid_name": kid_name, "updated_at": datetime.now(timezone.utc).isoformat()}
        if frequency is not None:
            data["letter_frequency_hours"] = frequency
        if interests is not None:
            # Pass dict directly — supabase-py handles dict → jsonb natively
            # DO NOT json.dumps() here, that double-encodes and breaks reads
            data["interests"] = interests
        supabase.table("profiles").upsert(data, on_conflict="kid_name").execute()
        logger.info(f"Profile updated for {kid_name}: interests={interests is not None}")
    except Exception as e:
        logger.error(f"DB upsert_profile: {e}")


def db_create_session(kid_name: str, letter_text: str) -> Optional[str]:
    if not supabase:
        return None
    try:
        r = supabase.table("sessions").insert({
            "kid_name": kid_name,
            "letter_text": letter_text,
        }).execute()
        return r.data[0]["id"]
    except Exception as e:
        logger.error(f"DB create_session: {e}")
        return None


def db_update_session(session_id: str, **kwargs):
    if not supabase or not session_id:
        return
    try:
        kwargs["ended_at"] = datetime.now(timezone.utc).isoformat()
        supabase.table("sessions").update(kwargs).eq("id", session_id).execute()
    except Exception as e:
        logger.error(f"DB update_session: {e}")


def db_save_observation(session_id: str, kid_name: str, result):
    if not supabase or not session_id:
        return
    try:
        row = result.to_db_dict()
        row["session_id"] = session_id
        row["kid_name"] = kid_name
        supabase.table("observations").insert(row).execute()
    except Exception as e:
        logger.error(f"DB save_observation: {e}")


def db_save_scoring_logs(session_id: str, logs: list):
    if not supabase or not session_id or not logs:
        return
    try:
        rows = [{
            "session_id": session_id,
            "dimension": log["dimension"],
            "child_text": log["child_text"],
            "ember_text": log["ember_text"],
            "score": log["score"],
            "confidence": log["confidence"],
            "reasoning": log["reasoning"],
            "raw_llm_response": log["raw_llm_response"],
            "model_used": LLM_MODEL,
        } for log in logs]
        supabase.table("scoring_logs").insert(rows).execute()
    except Exception as e:
        logger.error(f"DB save_scoring_logs: {e}")


def db_save_conversation(session_id: str, kid_name: str, role: str, content: str, content_type: str = "text"):
    if not supabase:
        return
    try:
        supabase.table("conversations").insert({
            "session_id": session_id,
            "kid_name": kid_name,
            "role": role,
            "content": content,
            "content_type": content_type,
        }).execute()
    except Exception as e:
        logger.error(f"DB save_conversation: {e}")


def db_get_history(kid_name: str, limit: int = 20) -> list:
    if not supabase:
        return []
    try:
        r = supabase.table("conversations").select("role, content, content_type, created_at").eq(
            "kid_name", kid_name
        ).order("created_at", desc=True).limit(limit).execute()
        return list(reversed(r.data)) if r.data else []
    except Exception as e:
        logger.error(f"DB get_history: {e}")
        return []


def db_get_next_letter(kid_name: str) -> Optional[str]:
    """Retrieve a pre-generated letter if one exists."""
    if not supabase:
        return None
    try:
        r = supabase.table("profiles").select("next_letter_text").eq("kid_name", kid_name).execute()
        if r.data and r.data[0].get("next_letter_text"):
            return r.data[0]["next_letter_text"]
    except Exception as e:
        logger.error(f"DB get_next_letter: {e}")
    return None


def db_save_next_letter(kid_name: str, letter_text: str):
    """Store a pre-generated letter for the kid's next session."""
    if not supabase:
        return
    try:
        supabase.table("profiles").update({
            "next_letter_text": letter_text,
            "next_letter_generated_at": datetime.now(timezone.utc).isoformat(),
        }).eq("kid_name", kid_name).execute()
        logger.info(f"Pre-generated next letter for {kid_name} ({len(letter_text)} chars)")
    except Exception as e:
        logger.error(f"DB save_next_letter: {e}")


def db_clear_next_letter(kid_name: str):
    """Clear the pre-generated letter after it's been used."""
    if not supabase:
        return
    try:
        supabase.table("profiles").update({
            "next_letter_text": None,
            "next_letter_generated_at": None,
        }).eq("kid_name", kid_name).execute()
    except Exception as e:
        logger.error(f"DB clear_next_letter: {e}")


# ─── Pre-generation (runs async after scoring, doesn't block response) ─────

async def pregenerate_next_letter(kid_name: str):
    """Generate and store Ember's next letter in the background.
    Called after a reply is scored, so the letter is ready instantly next time."""
    try:
        profile = db_get_profile(kid_name)
        interests = profile.get("interests", {}) if profile else {}
        history = db_get_history(kid_name, 10)

        system = EMBER_SYSTEM_PROMPT.format(
            kid_name=kid_name,
            interests_block=build_interests_block(interests),
            history_block=build_history_block(history),
        )

        resp = await anthropic_client.messages.create(
            model=LLM_MODEL,
            system=system,
            messages=[{"role": "user", "content": "Write your next letter to the child."}],
            max_tokens=400,
            temperature=0.9,
        )
        letter_text = resp.content[0].text.strip()
        db_save_next_letter(kid_name, letter_text)
    except Exception as e:
        logger.error(f"Pre-generation failed for {kid_name}: {e}")


# ─── API Endpoints ──────────────────────────────────────────────────────────

@app.post("/api/setup")
async def setup_profile(kid_name: str = Form(...), frequency: int = Form(24)):
    """Create or update a kid's profile."""
    if not kid_name.strip():
        raise HTTPException(400, "Name is required")

    db_upsert_profile(kid_name.strip(), frequency)

    profile = db_get_profile(kid_name.strip())
    interests = profile.get("interests", {}) if profile else {}

    return {
        "status": "ok",
        "kid_name": kid_name.strip(),
        "frequency": frequency,
        "interests": interests,
        "has_history": len(db_get_history(kid_name.strip(), 1)) > 0,
    }


@app.post("/api/letter")
async def generate_letter(kid_name: str = Form(...)):
    """Generate a new letter from Ember using Claude.
    If a pre-generated letter exists (from after the last reply), serve it instantly."""
    
    # Check for pre-generated letter first — zero latency path
    pregenerated = db_get_next_letter(kid_name)
    if pregenerated:
        logger.info(f"Serving pre-generated letter for {kid_name}")
        db_clear_next_letter(kid_name)
        session_id = db_create_session(kid_name, pregenerated)
        db_save_conversation(session_id, kid_name, "ember", pregenerated, "text")
        return {
            "letter": pregenerated,
            "session_id": session_id,
        }

    # No pre-generated letter — generate fresh (first-time or expired)
    logger.info(f"Generating fresh letter for {kid_name} (no pre-generated available)")
    profile = db_get_profile(kid_name)
    interests = profile.get("interests", {}) if profile else {}
    history = db_get_history(kid_name, 10)

    system = EMBER_SYSTEM_PROMPT.format(
        kid_name=kid_name,
        interests_block=build_interests_block(interests),
        history_block=build_history_block(history),
    )

    try:
        resp = await anthropic_client.messages.create(
            model=LLM_MODEL,
            system=system,
            messages=[{"role": "user", "content": "Write your next letter to the child."}],
            max_tokens=400,
            temperature=0.9,
        )
        letter_text = resp.content[0].text.strip()
    except Exception as e:
        logger.error(f"Letter generation error: {e}")
        raise HTTPException(500, f"Failed to generate letter: {e}")

    # Save to DB
    session_id = db_create_session(kid_name, letter_text)
    db_save_conversation(session_id, kid_name, "ember", letter_text, "text")

    return {
        "letter": letter_text,
        "session_id": session_id,
    }


@app.post("/api/tts")
async def text_to_speech(text: str = Form(...)):
    """Convert text to speech using ElevenLabs."""
    if not ELEVENLABS_API_KEY:
        raise HTTPException(400, "ElevenLabs API key not configured")

    try:
        resp = await http_client.post(
            f"{ELEVENLABS_TTS_URL}/{ELEVENLABS_VOICE_ID}",
            headers={
                "xi-api-key": ELEVENLABS_API_KEY,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            json={
                "text": text,
                "model_id": TTS_MODEL,
                "voice_settings": {
                    "stability": 0.30,           # LOW = more emotional variation, less robotic
                    "similarity_boost": 0.75,     # Moderate = keeps voice character while allowing range
                    "style": 0.65,                # HIGH = more dramatic, more personality
                    "use_speaker_boost": True,     # Clearer, more present
                },
            },
        )
        resp.raise_for_status()
        return Response(content=resp.content, media_type="audio/mpeg")
    except Exception as e:
        logger.error(f"TTS error: {e}")
        raise HTTPException(500, f"TTS failed: {e}")


@app.post("/api/reply/voice")
async def process_voice_reply(
    kid_name: str = Form(...),
    session_id: str = Form(...),
    audio: UploadFile = File(...),
):
    """Process a voice reply: Sarvam STT → Claude scoring → Supabase."""
    audio_bytes = await audio.read()
    logger.info(f"Voice reply from {kid_name}: {len(audio_bytes):,} bytes")

    # 1. Transcribe with Sarvam
    transcript = ""
    if SARVAM_API_KEY:
        try:
            resp = await http_client.post(
                SARVAM_STT_URL,
                headers={"api-subscription-key": SARVAM_API_KEY},
                files={"file": ("recording.webm", audio_bytes, "audio/webm")},
                data={"model": STT_MODEL, "language_code": "unknown", "mode": "transcribe"},
            )
            if resp.status_code != 200:
                logger.error(f"STT HTTP {resp.status_code}: {resp.text[:500]}")
                transcript = "[Voice message — STT error]"
            else:
                stt_response = resp.json()
                transcript = stt_response.get("transcript", "").strip()
                logger.info(f"STT transcript: \"{transcript}\" | full response: {stt_response}")
        except Exception as e:
            logger.error(f"STT exception: {type(e).__name__}: {e}")
            transcript = "[Voice message — STT unavailable]"
    else:
        transcript = "[Voice message — Sarvam API key not configured]"

    if not transcript:
        transcript = "[Empty voice message]"

    # 2. Get Ember's letter for context
    profile = db_get_profile(kid_name)
    history = db_get_history(kid_name, 6)
    ember_text = ""
    if supabase:
        try:
            s = supabase.table("sessions").select("letter_text").eq("id", session_id).execute()
            ember_text = s.data[0]["letter_text"] if s.data else ""
        except:
            pass

    # 3. Score with Claude (all dimensions in parallel)
    scoring_result = await score_interaction(anthropic_client, transcript, ember_text)

    # 4. Save everything
    db_save_conversation(session_id, kid_name, "kid", transcript, "voice")
    db_save_observation(session_id, kid_name, scoring_result)
    db_save_scoring_logs(session_id, scoring_result.logs)
    db_update_session(session_id, reply_type="voice", reply_transcript=transcript, summary=scoring_result.summary)

    # 5. Update interests
    if scoring_result.topics:
        logger.info(f"Topics extracted for {kid_name}: {scoring_result.topics}")
        interests = (profile.get("interests", {}) if profile else {}) or {}
        existing_topics = interests.get("topics", [])
        merged_topics = list(dict.fromkeys(existing_topics + scoring_result.topics))[-20:]
        interests["topics"] = merged_topics
        interests["latest_scores"] = {
            "curiosity": scoring_result.curiosity_score,
            "creativity": scoring_result.creativity_score,
            "empathy": scoring_result.empathy_score,
            "confidence": scoring_result.confidence_score,
            "humor": scoring_result.humor_score,
        }
        db_upsert_profile(kid_name, interests=interests)
    else:
        logger.warning(f"No topics extracted for {kid_name} from voice reply")

    # 6. Pre-generate next letter in background (doesn't block response)
    asyncio.create_task(pregenerate_next_letter(kid_name))

    return {
        "transcript": transcript,
        "scores": {
            "curiosity": scoring_result.curiosity_score,
            "creativity": scoring_result.creativity_score,
            "empathy": scoring_result.empathy_score,
            "confidence": scoring_result.confidence_score,
            "humor": scoring_result.humor_score,
        },
        "mood": scoring_result.mood,
        "topics": scoring_result.topics,
        "highlight": scoring_result.highlight,
        "summary": scoring_result.summary,
    }


@app.post("/api/reply/drawing")
async def process_drawing_reply(
    kid_name: str = Form(...),
    session_id: str = Form(...),
    image: UploadFile = File(...),
):
    """Process a drawing reply: Claude Vision describes → Claude scoring → Supabase."""
    image_bytes = await image.read()
    image_b64 = base64.b64encode(image_bytes).decode()
    logger.info(f"Drawing reply from {kid_name}: {len(image_bytes):,} bytes")

    # 1. Describe the drawing with Claude Vision
    try:
        resp = await anthropic_client.messages.create(
            model=LLM_MODEL,
            max_tokens=200,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                    {"type": "text", "text": "Describe this child's drawing in 2-3 short sentences. Be warm and appreciative of the effort."},
                ],
            }],
        )
        description = resp.content[0].text.strip()
    except Exception as e:
        logger.error(f"Image description error: {e}")
        description = "[Drawing received — could not describe]"

    # 2. Get Ember's letter for context
    profile = db_get_profile(kid_name)
    ember_text = ""
    if supabase:
        try:
            s = supabase.table("sessions").select("letter_text").eq("id", session_id).execute()
            ember_text = s.data[0]["letter_text"] if s.data else ""
        except:
            pass

    # 3. Score
    child_text = f"[Drawing: {description}]"
    scoring_result = await score_interaction(anthropic_client, child_text, ember_text)

    # 4. Save
    db_save_conversation(session_id, kid_name, "kid", child_text, "drawing")
    db_save_observation(session_id, kid_name, scoring_result)
    db_save_scoring_logs(session_id, scoring_result.logs)
    db_update_session(session_id, reply_type="drawing", reply_image_description=description, summary=scoring_result.summary)

    # 5. Update interests
    if scoring_result.topics:
        logger.info(f"Topics extracted for {kid_name}: {scoring_result.topics}")
        interests = (profile.get("interests", {}) if profile else {}) or {}
        existing_topics = interests.get("topics", [])
        merged_topics = list(dict.fromkeys(existing_topics + scoring_result.topics))[-20:]
        interests["topics"] = merged_topics
        interests["latest_scores"] = {
            "curiosity": scoring_result.curiosity_score,
            "creativity": scoring_result.creativity_score,
            "empathy": scoring_result.empathy_score,
            "confidence": scoring_result.confidence_score,
            "humor": scoring_result.humor_score,
        }
        db_upsert_profile(kid_name, interests=interests)
    else:
        logger.warning(f"No topics extracted for {kid_name} from drawing reply")

    # 6. Pre-generate next letter in background (doesn't block response)
    asyncio.create_task(pregenerate_next_letter(kid_name))

    return {
        "description": description,
        "scores": {
            "curiosity": scoring_result.curiosity_score,
            "creativity": scoring_result.creativity_score,
            "empathy": scoring_result.empathy_score,
            "confidence": scoring_result.confidence_score,
            "humor": scoring_result.humor_score,
        },
        "mood": scoring_result.mood,
        "topics": scoring_result.topics,
        "highlight": scoring_result.highlight,
        "summary": scoring_result.summary,
    }


@app.get("/api/history/{kid_name}")
async def get_history(kid_name: str, limit: int = 50):
    history = db_get_history(kid_name, limit)
    return {"history": history}


# ─── Parent Dashboard API ──────────────────────────────────────────────────

@app.get("/api/overview")
async def api_overview(kid_name: Optional[str] = None):
    if not supabase:
        return {"error": "Supabase not configured"}

    try:
        sessions_q = supabase.table("sessions").select("*").order("started_at", desc=True)
        obs_q = supabase.table("observations").select("*")
        if kid_name:
            sessions_q = sessions_q.eq("kid_name", kid_name)
            obs_q = obs_q.eq("kid_name", kid_name)

        sessions = sessions_q.execute()
        observations = obs_q.execute()

        total_sessions = len(sessions.data)

        # Aggregate scores over time
        score_trend = []
        for obs in observations.data:
            score_trend.append({
                "date": obs["created_at"],
                "curiosity": obs["curiosity_score"],
                "creativity": obs["creativity_score"],
                "empathy": obs["empathy_score"],
                "confidence": obs["confidence_score"],
                "humor": obs["humor_score"],
                "mood": obs["mood"],
            })

        # Average scores
        if observations.data:
            n = len(observations.data)
            avg = {
                "curiosity": round(sum(o["curiosity_score"] for o in observations.data) / n, 1),
                "creativity": round(sum(o["creativity_score"] for o in observations.data) / n, 1),
                "empathy": round(sum(o["empathy_score"] for o in observations.data) / n, 1),
                "confidence": round(sum(o["confidence_score"] for o in observations.data) / n, 1),
                "humor": round(sum(o["humor_score"] for o in observations.data) / n, 1),
            }
        else:
            avg = {}

        # Top highlights
        highlights = [
            {"text": obs["highlight"], "date": obs["created_at"], "mood": obs["mood"]}
            for obs in observations.data if obs.get("highlight")
        ]

        # Topics
        topic_counts = {}
        for obs in observations.data:
            for t in obs.get("topics", []):
                topic_counts[t] = topic_counts.get(t, 0) + 1

        return {
            "total_sessions": total_sessions,
            "average_scores": avg,
            "score_trend": score_trend,
            "highlights": highlights[:10],
            "topics": topic_counts,
            "recent_sessions": sessions.data[:10],
        }
    except Exception as e:
        logger.error(f"Overview error: {e}")
        return {"error": str(e)}


@app.get("/api/sessions")
async def api_sessions(kid_name: Optional[str] = None):
    if not supabase:
        return {"error": "Supabase not configured"}
    q = supabase.table("sessions").select("*").order("started_at", desc=True)
    if kid_name:
        q = q.eq("kid_name", kid_name)
    result = q.execute()
    return {"sessions": result.data}


@app.get("/api/sessions/{session_id}")
async def api_session_detail(session_id: str):
    if not supabase:
        return {"error": "Supabase not configured"}
    session = supabase.table("sessions").select("*").eq("id", session_id).execute()
    observations = supabase.table("observations").select("*").eq("session_id", session_id).execute()
    conversations = supabase.table("conversations").select("*").eq("session_id", session_id).order("created_at").execute()
    return {
        "session": session.data[0] if session.data else None,
        "observations": observations.data,
        "conversations": conversations.data,
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "agent": "ember",
        "supabase": "connected" if supabase else "not configured",
        "tts": "configured" if ELEVENLABS_API_KEY else "not configured",
        "stt": "configured" if SARVAM_API_KEY else "not configured",
    }


# ─── Serve frontend ────────────────────────────────────────────────────────

if os.path.isdir(FRONTEND_DIR):
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

# ─── Run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
