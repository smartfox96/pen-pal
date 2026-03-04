# Letters from Impossible Pen Pals 🐉

A voice-first app where kids ages 6-10 exchange daily letters with Ember, a baby dragon pen pal. Kids listen to Ember's audio letters, then reply by talking or drawing. Every interaction is analyzed for curiosity, creativity, empathy, confidence, and humor — viewable on a parent dashboard.

## Project Structure

```
pen-pals/
├── backend/
│   ├── server.py           ← FastAPI server (all API endpoints)
│   ├── scoring.py          ← Per-dimension rubric-based scoring (5 LLM calls in parallel)
│   ├── schema.sql          ← Run this in Supabase SQL editor to create all tables
│   ├── requirements.txt
│   ├── .env.example        ← Copy to .env and add your API keys
│   └── .env                ← Your actual keys (git-ignored)
├── frontend/
│   ├── index.html          ← Kid-facing voice + drawing UI
│   └── dashboard.html      ← Parent analytics dashboard
├── .gitignore
└── README.md
```

## How It Works

```
┌─────────────────────────────────────────────────────────────┐
│                    LETTER GENERATION                         │
│                                                             │
│  Claude (Ember's brain)  →  ElevenLabs TTS  →  Kid listens │
│  - uses conversation history                                │
│  - uses stored interests                                    │
│  - writes in-character as a baby dragon                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    KID REPLIES                               │
│                                                             │
│  Option A: 🎤 Voice                                         │
│    Recording → Sarvam STT → transcript                      │
│                                                             │
│  Option B: 🎨 Drawing                                       │
│    Canvas → Claude Vision → description                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    SCORING (parallel)                        │
│                                                             │
│  Claude scores on 5 dimensions (all run simultaneously):    │
│    🔍 Curiosity    (1-10)                                    │
│    🎨 Creativity   (1-10)                                    │
│    💛 Empathy      (1-10)                                    │
│    💪 Confidence   (1-10)                                    │
│    😄 Humor        (1-10)                                    │
│                                                             │
│  + extracts: topics, mood, highlights, summary              │
│  + logs full chain-of-thought for future fine-tuning        │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    PERSISTENCE (Supabase)                    │
│                                                             │
│  profiles        → kid name, interests, frequency           │
│  sessions        → each letter exchange                     │
│  conversations   → full message history                     │
│  observations    → scores per exchange                      │
│  scoring_logs    → raw LLM reasoning (training data)        │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    FEEDBACK LOOP                             │
│                                                             │
│  Interests + scores feed BACK into Ember's prompt:          │
│  If a kid loves dinosaurs → Ember talks about dragons       │
│  who are friends with dinosaurs. Personalized letters!      │
└─────────────────────────────────────────────────────────────┘
```

## Setup

### 1. Supabase (database)

1. Create a free project at [supabase.com](https://supabase.com)
2. Go to **SQL Editor** and paste the entire contents of `backend/schema.sql` → click **Run**
3. Go to **Settings → API** and copy:
   - **Project URL** (looks like `https://abc123.supabase.co`)
   - **service_role key** (the long `eyJ...` key — use service role, not anon)

### 2. API Keys

| Provider | What it does | Get it from |
|----------|-------------|-------------|
| **Anthropic** | Ember's brain — letter generation + scoring | [console.anthropic.com](https://console.anthropic.com) |
| **Sarvam AI** | Speech-to-text — transcribes kid's voice | [dashboard.sarvam.ai](https://dashboard.sarvam.ai) |
| **ElevenLabs** | Text-to-speech — Ember's expressive voice | [elevenlabs.io](https://elevenlabs.io) |
| **Supabase** | Database — stores everything | [supabase.com](https://supabase.com) |

### 3. Backend

```bash
cd backend

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Open .env in your editor and paste all 4 API keys

# Run the server
python server.py
```

The server starts at `http://localhost:8000`.

### 4. Use It

| URL | What |
|-----|------|
| [http://localhost:8000/app](http://localhost:8000/app) | Kid talks to Ember |
| [http://localhost:8000/app/dashboard.html](http://localhost:8000/app/dashboard.html) | Parent dashboard |
| [http://localhost:8000/health](http://localhost:8000/health) | Health check (shows which services are connected) |
| [http://localhost:8000/docs](http://localhost:8000/docs) | FastAPI auto-generated API docs |

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/api/setup` | Create/update kid profile |
| `POST` | `/api/letter` | Generate Ember's letter |
| `POST` | `/api/tts` | Convert text to speech (ElevenLabs) |
| `POST` | `/api/reply/voice` | Process voice reply (Sarvam STT → Claude scoring) |
| `POST` | `/api/reply/drawing` | Process drawing reply (Claude Vision → scoring) |
| `GET` | `/api/history/{kid_name}` | Conversation history |
| `GET` | `/api/overview` | Parent dashboard data |
| `GET` | `/api/sessions` | All sessions |
| `GET` | `/api/sessions/{id}` | Session detail with scores |
| `GET` | `/health` | Service status |

## Scoring Architecture

Each of the 5 dimensions runs as an **independent LLM call** with its own rubric and calibration examples. All 5 + content extraction run in parallel via `asyncio.gather`, so total scoring time is ~1-2 seconds (the time of the slowest single call), not the sum of all calls.

Each scoring call:
1. Has a detailed rubric with concrete level definitions (1-10)
2. Includes calibration examples that anchor the scale
3. Requires chain-of-thought reasoning before scoring
4. Reports a confidence level (high/medium/low)
5. Logs the full LLM response for future fine-tuning

The `scoring_logs` table stores every raw LLM output, enabling:
- Human review of low-confidence scores
- Export as fine-tuning datasets
- Tracking scoring drift across model versions

## Database Tables

| Table | Purpose |
|-------|---------|
| `profiles` | Kid name, interests, letter frequency preference |
| `sessions` | Each letter exchange (Ember writes → kid replies) |
| `conversations` | Full message history (both sides) |
| `observations` | Scored dimensions per exchange |
| `scoring_logs` | Raw LLM reasoning for every scoring call |

Views: `kid_score_trends`, `topic_engagement`, `session_overview`

## Graceful Degradation

The app works with **any combination of API keys**:

| Keys configured | What works |
|----------------|------------|
| Anthropic only | Letters generated, browser TTS fallback, scoring works, no STT |
| + ElevenLabs | Natural expressive voice for Ember's letters |
| + Sarvam | Voice replies transcribed to text |
| + Supabase | Full persistence, parent dashboard, feedback loop |
| None | App won't generate letters — all keys needed for core flow |

## Tech Stack

- **Backend**: Python, FastAPI, AsyncAnthropic
- **Frontend**: Vanilla HTML/CSS/JS (no build step)
- **LLM**: Claude Sonnet 4 (via Anthropic API)
- **TTS**: ElevenLabs Multilingual v2
- **STT**: Sarvam AI saaras:v2
- **Database**: Supabase (PostgreSQL)
