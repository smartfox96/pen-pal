-- =============================================================================
-- Letters from Impossible Pen Pals — Supabase Schema
-- Run this in your Supabase SQL Editor (https://supabase.com/dashboard)
-- =============================================================================

-- Profiles: one per child
create table if not exists profiles (
    id uuid primary key default gen_random_uuid(),
    kid_name text not null unique,
    letter_frequency_hours int not null default 24,
    interests jsonb not null default '{}',
    next_letter_text text,                  -- pre-generated letter ready for next session
    next_letter_generated_at timestamptz,   -- when the pre-generated letter was created
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- Sessions: one per "letter exchange" (Ember writes → kid replies)
create table if not exists sessions (
    id uuid primary key default gen_random_uuid(),
    kid_name text not null references profiles(kid_name) on delete cascade,
    started_at timestamptz not null default now(),
    ended_at timestamptz,
    letter_text text,                   -- Ember's generated letter
    reply_type text,                    -- 'voice', 'drawing', 'both'
    reply_transcript text,              -- kid's voice reply transcript
    reply_image_description text,       -- Claude's description of kid's drawing
    summary text,                       -- LLM-generated session summary
    created_at timestamptz not null default now()
);

-- Observations: multi-dimension scoring per session
create table if not exists observations (
    id uuid primary key default gen_random_uuid(),
    session_id uuid not null references sessions(id) on delete cascade,
    kid_name text not null references profiles(kid_name) on delete cascade,

    -- Topics and content (factual extraction, not scored)
    topics text[] not null default '{}',
    highlight text,

    -- Curiosity: is the child actively exploring (1-10)
    curiosity_score int not null default 5 check (curiosity_score between 1 and 10),
    curiosity_confidence text not null default 'medium',

    -- Creativity: originality of response (1-10)
    creativity_score int not null default 5 check (creativity_score between 1 and 10),
    creativity_confidence text not null default 'medium',

    -- Empathy: caring/emotional awareness (1-10)
    empathy_score int not null default 5 check (empathy_score between 1 and 10),
    empathy_confidence text not null default 'medium',

    -- Confidence: openness in expressing themselves (1-10)
    confidence_score int not null default 5 check (confidence_score between 1 and 10),
    confidence_confidence text not null default 'medium',

    -- Humor: playfulness (1-10)
    humor_score int not null default 5 check (humor_score between 1 and 10),
    humor_confidence text not null default 'medium',

    -- Mood: emotional state
    mood text not null default 'neutral',

    created_at timestamptz not null default now()
);

-- Scoring logs: raw LLM outputs for each scoring call (training data)
create table if not exists scoring_logs (
    id uuid primary key default gen_random_uuid(),
    session_id uuid not null references sessions(id) on delete cascade,
    dimension text not null,
    child_text text not null,
    ember_text text not null,
    score text not null,
    confidence text not null,
    reasoning text not null,
    raw_llm_response text not null,
    model_used text not null default 'claude-sonnet-4-20250514',
    -- For future human review
    human_score text,
    human_reviewed_at timestamptz,
    reviewer_notes text,
    created_at timestamptz not null default now()
);

-- Conversation history: stores all messages for context
create table if not exists conversations (
    id uuid primary key default gen_random_uuid(),
    session_id uuid references sessions(id) on delete cascade,
    kid_name text not null references profiles(kid_name) on delete cascade,
    role text not null check (role in ('ember', 'kid')),
    content text not null,
    content_type text not null default 'text' check (content_type in ('text', 'voice', 'drawing')),
    created_at timestamptz not null default now()
);

-- ─── Indexes ───────────────────────────────────────────────────────────────

create index if not exists idx_sessions_kid on sessions(kid_name);
create index if not exists idx_observations_session on observations(session_id);
create index if not exists idx_observations_kid on observations(kid_name);
create index if not exists idx_observations_topics on observations using gin(topics);
create index if not exists idx_conversations_kid on conversations(kid_name);
create index if not exists idx_conversations_session on conversations(session_id);
create index if not exists idx_scoring_logs_session on scoring_logs(session_id);
create index if not exists idx_scoring_logs_dimension on scoring_logs(dimension);
create index if not exists idx_scoring_logs_unreviewed on scoring_logs(human_score) where human_score is null;

-- ─── Views ─────────────────────────────────────────────────────────────────

-- Per-kid score averages over time
create or replace view kid_score_trends as
select
    o.kid_name,
    date_trunc('day', o.created_at) as day,
    round(avg(o.curiosity_score), 1) as avg_curiosity,
    round(avg(o.creativity_score), 1) as avg_creativity,
    round(avg(o.empathy_score), 1) as avg_empathy,
    round(avg(o.confidence_score), 1) as avg_confidence,
    round(avg(o.humor_score), 1) as avg_humor,
    count(*) as exchanges
from observations o
group by o.kid_name, date_trunc('day', o.created_at)
order by day desc;

-- Topic engagement across all kids
create or replace view topic_engagement as
select
    unnest(o.topics) as topic,
    o.kid_name,
    round(avg(o.curiosity_score), 1) as avg_curiosity,
    round(avg(o.creativity_score), 1) as avg_creativity,
    count(*) as times_discussed,
    max(o.created_at) as last_discussed
from observations o
group by unnest(o.topics), o.kid_name
order by avg_curiosity desc;

-- Session overview for parent dashboard
create or replace view session_overview as
select
    s.id,
    s.kid_name,
    s.started_at,
    s.ended_at,
    s.reply_type,
    s.summary,
    o.curiosity_score,
    o.creativity_score,
    o.empathy_score,
    o.confidence_score,
    o.humor_score,
    o.mood,
    o.topics,
    o.highlight
from sessions s
left join observations o on o.session_id = s.id
order by s.started_at desc;

-- ─── Row Level Security ────────────────────────────────────────────────────

alter table profiles enable row level security;
alter table sessions enable row level security;
alter table observations enable row level security;
alter table scoring_logs enable row level security;
alter table conversations enable row level security;

create policy "Service role full access" on profiles for all using (true) with check (true);
create policy "Service role full access" on sessions for all using (true) with check (true);
create policy "Service role full access" on observations for all using (true) with check (true);
create policy "Service role full access" on scoring_logs for all using (true) with check (true);
create policy "Service role full access" on conversations for all using (true) with check (true);
