import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini").strip()

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "counselor.db"
JSON_BACKUP_PATH = DATA_DIR / "memories_backup.json"

SHORT_TERM_TURNS = 6
TOP_K_MEMORIES = 5
SUMMARY_EVERY_TURNS = 4
EMPATHY_THRESHOLD = 0.7

DISCLAIMER_TEXT = (
    "안내: 본 AI 카운슬러 서비스는 전문 의료·심리 상담을 대체하지 않습니다. "
    "심각한 위기 상황이라면 자살예방상담전화 109, 정신건강상담전화 1577-0199 등 전문 기관에 도움을 요청해 주세요."
)

CRISIS_KEYWORDS = [
    "자살", "죽고 싶", "죽고싶", "자해", "극단적 선택", "끝내고 싶", "살기 싫", "사라지고 싶"
]


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                ended_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                persona TEXT DEFAULT 'standard',
                emotions_json TEXT DEFAULT '{}',
                pii_masked INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                key_topics_json TEXT NOT NULL,
                notable_facts_json TEXT NOT NULL,
                avg_sadness REAL DEFAULT 0.0,
                avg_anxiety REAL DEFAULT 0.0,
                avg_anger REAL DEFAULT 0.0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                scheduled_time TEXT NOT NULL,
                message TEXT NOT NULL,
                delivered INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO users (user_id, display_name, created_at) VALUES (?, ?, ?)",
            ("user_001", "기본 사용자", datetime.now().isoformat()),
        )
        conn.commit()


def ensure_user(user_id: str, display_name: Optional[str] = None):
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users (user_id, display_name, created_at) VALUES (?, ?, ?)",
            (user_id, display_name or user_id, now),
        )
        if display_name:
            conn.execute("UPDATE users SET display_name = ? WHERE user_id = ?", (display_name, user_id))
        conn.commit()


def mask_pii(text: str) -> tuple[str, bool]:
    masked = text
    changed = False

    email_pattern = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
    if re.search(email_pattern, masked):
        masked = re.sub(email_pattern, "[이메일_마스킹]", masked)
        changed = True

    phone_pattern = r"\b0\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}\b"
    if re.search(phone_pattern, masked):
        masked = re.sub(phone_pattern, "[전화번호_마스킹]", masked)
        changed = True

    address_pattern = r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)(?:특별시|광역시|특별자치시|도)?\s+[가-힣0-9]+(?:시|군|구)\s+[가-힣0-9\-]+(?:로|길|동|읍|면)(?:\s*[0-9\-]+)?"
    if re.search(address_pattern, masked):
        masked = re.sub(address_pattern, "[주소_마스킹]", masked)
        changed = True

    return masked, changed


def detect_crisis(text: str) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in CRISIS_KEYWORDS)


def analyze_emotions_and_persona(text: str) -> tuple[dict, str]:
    sadness = min(1.0, round(0.15 + 0.25 * sum(w in text for w in ["슬프", "우울", "힘들", "지쳐", "외로", "눈물", "미루", "안하고", "버겁", "많아"]), 2))
    anxiety = min(1.0, round(0.15 + 0.25 * sum(w in text for w in ["불안", "걱정", "초조", "두려", "떨려", "막막", "할거", "할 일", "책임"]), 2))
    anger = min(1.0, round(0.10 + 0.25 * sum(w in text for w in ["화나", "짜증", "분노", "억울", "열받", "답답"]), 2))

    if client:
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "사용자의 발화에서 감정 점수를 0.0~1.0 사이 실수로 평가해 JSON으로만 답하세요. "
                            '형식: {"sadness": 0.0, "anxiety": 0.0, "anger": 0.0}'
                        ),
                    },
                    {"role": "user", "content": text},
                ],
            )
            parsed = json.loads(resp.choices[0].message.content or "{}")
            sadness = round(max(0.0, min(1.0, float(parsed.get("sadness", sadness)))), 2)
            anxiety = round(max(0.0, min(1.0, float(parsed.get("anxiety", anxiety)))), 2)
            anger = round(max(0.0, min(1.0, float(parsed.get("anger", anger)))), 2)
        except Exception:
            pass

    scores = {"sadness": sadness, "anxiety": anxiety, "anger": anger}
    persona = "empathetic" if max(scores.values()) >= EMPATHY_THRESHOLD else "standard"
    return scores, persona


def fetch_top_memories(user_id: str, limit: int = TOP_K_MEMORIES, query: str = "") -> List[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, session_id, summary, key_topics_json, notable_facts_json,
                   avg_sadness, avg_anxiety, avg_anger, created_at
            FROM memories
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()

    q = query.strip().lower()
    result = []
    for r in rows:
        topics = json.loads(r["key_topics_json"])
        facts = json.loads(r["notable_facts_json"])
        haystack = f"{r['summary']} {' '.join(topics)} {' '.join(facts)}".lower()
        if q and q not in haystack:
            continue
        result.append(
            {
                "id": r["id"],
                "user_id": r["user_id"],
                "session_id": r["session_id"],
                "summary": r["summary"],
                "key_topics": topics,
                "notable_facts": facts,
                "avg_sadness": r["avg_sadness"],
                "avg_anxiety": r["avg_anxiety"],
                "avg_anger": r["avg_anger"],
                "created_at": r["created_at"],
            }
        )
        if len(result) >= limit:
            break
    return result


def fetch_recent_messages(session_id: str, limit: int = SHORT_TERM_TURNS * 2) -> List[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content, persona, emotions_json, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    rows = list(reversed(rows))
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "persona": r["persona"],
            "emotions": json.loads(r["emotions_json"] or "{}"),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def export_json_backup():
    with get_conn() as conn:
        mem_rows = conn.execute("SELECT * FROM memories ORDER BY id ASC").fetchall()
    payload = {
        "exported_at": datetime.now().isoformat(),
        "memories": [
            {
                "id": r["id"],
                "user_id": r["user_id"],
                "session_id": r["session_id"],
                "summary": r["summary"],
                "key_topics": json.loads(r["key_topics_json"]),
                "notable_facts": json.loads(r["notable_facts_json"]),
                "avg_sadness": r["avg_sadness"],
                "avg_anxiety": r["avg_anxiety"],
                "avg_anger": r["avg_anger"],
                "created_at": r["created_at"],
            }
            for r in mem_rows
        ],
    }
    JSON_BACKUP_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_and_save_memory(user_id: str, session_id: str):
    ensure_user(user_id)
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content, emotions_json
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    if not rows:
        return None

    user_texts = [r["content"] for r in rows if r["role"] == "user"]
    sad_vals, anx_vals, ang_vals = [], [], []
    for r in rows:
        em = json.loads(r["emotions_json"] or "{}")
        if "sadness" in em:
            sad_vals.append(float(em["sadness"]))
        if "anxiety" in em:
            anx_vals.append(float(em["anxiety"]))
        if "anger" in em:
            ang_vals.append(float(em["anger"]))

    avg_sad = round(sum(sad_vals) / len(sad_vals), 2) if sad_vals else 0.0
    avg_anx = round(sum(anx_vals) / len(anx_vals), 2) if anx_vals else 0.0
    avg_ang = round(sum(ang_vals) / len(ang_vals), 2) if ang_vals else 0.0

    summary = f"세션({session_id})에서 '{(user_texts[-1] if user_texts else '대화')[:45]}' 주제로 마음을 나누고 정리했습니다."
    key_topics = ["감정 정리", "일상 고민"]
    notable_facts = [t[:60] for t in user_texts[-2:]]

    if client and len(rows) >= 2:
        try:
            transcript = "\n".join(f"{r['role']}: {r['content']}" for r in rows[-12:])
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "상담 대화를 요약해 JSON으로만 답하세요. "
                            '형식: {"summary": "2~3문장 요약", "key_topics": ["주제1", "주제2"], "notable_facts": ["핵심 사실1", "핵심 사실2"]}'
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            summary = data.get("summary") or summary
            key_topics = data.get("key_topics") or key_topics
            notable_facts = data.get("notable_facts") or notable_facts
        except Exception:
            pass

    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO memories (
                user_id, session_id, summary, key_topics_json, notable_facts_json,
                avg_sadness, avg_anxiety, avg_anger, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                session_id,
                summary,
                json.dumps(key_topics, ensure_ascii=False),
                json.dumps(notable_facts, ensure_ascii=False),
                avg_sad,
                avg_anx,
                avg_ang,
                now,
            ),
        )
        conn.commit()

    export_json_backup()
    return {
        "summary": summary,
        "key_topics": key_topics,
        "notable_facts": notable_facts,
        "avg_sadness": avg_sad,
        "avg_anxiety": avg_anx,
        "avg_anger": avg_ang,
    }


def build_demo_reply(user_msg: str, persona: str, memories: List[dict], recent_msgs: List[dict] = None) -> str:
    recent_msgs = recent_msgs or []
    prev_user_msgs = [m["content"].strip() for m in recent_msgs if m.get("role") == "user" and m.get("content") != user_msg]
    last_topic = prev_user_msgs[-1] if prev_user_msgs else ""
    msg = user_msg.strip()
    compact = msg.replace(" ", "").lower()

    mem_hint = ""
    if memories:
        mem_hint = f" (지난 '{', '.join(memories[0]['key_topics'])}' 기억도 함께 참고하고 있어요.)"

    if any(k in compact for k in ["왜다른소리", "다른소리", "딴소리", "무슨소리", "내말안들어", "엉뚱한소리", "동문서답", "답답해"]):
        if last_topic:
            return (
                f"죄송해요, 방금 말씀에 바로 이어지지 못했네요{mem_hint} "
                f"방금 하신 '{msg}'와 직전에 꺼내신 '{last_topic[:28]}' 이야기를 기준으로 다시 맞춰볼게요. "
                "지금 가장 먼저 정리하고 싶은 건 어떤 쪽인가요?"
            )
        return (
            f"죄송해요, 제가 앞뒤를 놓치고 엉뚱하게 답했네요{mem_hint} "
            "방금 하신 말씀 기준으로 바로 답해 드릴게요. 어떤 부분부터 이야기해 볼까요?"
        )

    if any(k in compact for k in ["쉬운거부터", "쉬운것부터", "작은것부터", "그걸로할게", "그걸로하자", "좋아", "해볼게", "해볼게요"]):
        return (
            f"좋아요, 가장 쉬운 것부터 가볍게 시작해 볼게요{mem_hint} "
            "지금 당장 5분 안에 끝낼 수 있는 아주 작은 한 가지만 골라볼까요? "
            "거창하게 끝내려 하지 않고 손만 대보는 수준이면 어떤 게 제일 만만할까요?"
        )

    if any(w in msg for w in ["아까", "방금", "똑같", "이미 말"]):
        if last_topic:
            return (
                f"맞아요, 조금 전에 '{last_topic[:35]}' 이야기를 하셨죠{mem_hint} "
                "같은 고민이 이어질 때는 한꺼번에 풀려고 하기보다 '지금 당장 손에 잡히는 한 가지'만 딱 좁히는 게 훨씬 수월해요. "
                "지금 눈앞에 있는 것 중 딱 10분만 써볼 만한 부분은 어디일까요?"
            )
        return (
            f"제가 앞선 맥락을 놓친 것처럼 느껴지셨다면 죄송해요{mem_hint} "
            "지금 가장 먼저 풀고 싶은 고민 한 가지만 편하게 짚어주실래요?"
        )

    if any(w in msg for w in ["책임", "버겁", "감당", "너무 많아", "많아서", "일들이 많", "일이 많", "복잡해"]):
        return (
            f"해야 할 일과 감당해야 할 몫이 한꺼번에 겹치면 어디서부터 손을 대야 할지 막막해지죠{mem_hint} "
            "지금은 모든 걸 한 번에 해결하려 하기보다 '오늘 꼭 챙겨야 할 것'과 '잠깐 미뤄도 되는 것'을 나눠보는 게 좋아요. "
            "지금 머릿속을 가장 무겁게 누르는 책임이나 일 하나만 꼽아본다면 무엇인가요?"
        )

    if any(w in msg for w in ["마감", "급하", "미루", "미뤄", "과제", "프로그램", "할거", "할 일"]):
        turn_idx = len(prev_user_msgs) + 1
        variants = [
            (
                f"마감이 다가오는데 시작이 안 될 때는 '완벽하게 해내야 한다'는 부담이 커진 상태인 경우가 많아요{mem_hint} "
                "지금 당장 100% 완성하려 하지 말고, 뼈대나 첫 줄만 적어보는 것부터 시작해 볼까요?"
            ),
            (
                f"급하게 몰아서 하게 되면 진이 훨씬 빨리 빠지죠{mem_hint} "
                "지금 이 작업에서 '이것만 되면 일단 한숨 돌릴 수 있다' 싶은 핵심 하나는 무엇인가요?"
            ),
            (
                f"마감 압박 속에서 계속 미루게 될 때는 타이머를 짧게 걸고 작은 조각으로 쪼개는 게 도움이 돼요{mem_hint} "
                "지금 바로 5분 동안만 집중해 볼 수 있는 작은 단계를 하나 정해볼까요?"
            ),
        ]
        return variants[(turn_idx - 1) % len(variants)]

    if persona == "empathetic":
        return (
            f"'{msg[:30]}'라고 하신 걸 보니 지금 마음이 꽤 무겁고 지치신 것 같아요{mem_hint} "
            "혼자서 다 감당하려고 애쓰지 않으셔도 괜찮아요. "
            "지금 가장 마음에 걸리는 부분은 어떤 점인가요?"
        )

    turn_idx = len(prev_user_msgs) + 1
    if last_topic and len(msg) <= 15:
        return (
            f"'{last_topic[:25]}' 흐름에서 '{msg}'라고 말씀해 주셨군요{mem_hint} "
            "지금은 이 중에서 어떤 부분이 가장 걸리시나요?"
        )

    general_variants = [
        f"'{msg[:30]}'라고 말씀해 주셨군요{mem_hint} 지금 이 이야기가 어떤 상황이나 기분과 이어져 있나요?",
        f"'{msg[:30]}' 쪽으로 마음이 향하시는군요{mem_hint} 지금 가장 먼저 정리하고 싶은 건 무엇인가요?",
        f"'{msg[:30]}'에 대해 더 들어보고 싶어요{mem_hint} 이 중에서 지금 당장 신경 쓰이는 지점이 있나요?",
    ]
    return general_variants[(turn_idx - 1) % len(general_variants)]


init_db()

app = FastAPI(title="장기 기억 기반 AI 카운슬러")
from fastapi.staticfiles import StaticFiles

ASSETS_DIR = BASE_DIR.parent / "frontend" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UserRegisterRequest(BaseModel):
    user_id: str
    display_name: str


class SessionStartRequest(BaseModel):
    user_id: str = "user_001"
    session_id: str


class SessionEndRequest(BaseModel):
    user_id: str = "user_001"
    session_id: str


class ChatRequest(BaseModel):
    user_id: str = "user_001"
    session_id: str
    message: str


class MemoryUpdateRequest(BaseModel):
    summary: str
    key_topics: List[str] = ["수정된 주제"]


class ReminderCreateRequest(BaseModel):
    user_id: str = "user_001"
    scheduled_time: str
    message: str


@app.get("/")
def serve_frontend():
    html_path = BASE_DIR.parent / "frontend" / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return {"message": "AI Counselor API running."}


@app.get("/api/users")
def list_users():
    with get_conn() as conn:
        rows = conn.execute("SELECT user_id, display_name, created_at FROM users ORDER BY created_at ASC").fetchall()
    return {"users": [dict(r) for r in rows]}


@app.post("/api/users")
def register_or_switch_user(req: UserRegisterRequest):
    uid = req.user_id.strip()
    if not uid:
        raise HTTPException(status_code=400, detail="사용자 ID를 입력하세요.")
    ensure_user(uid, req.display_name.strip() or uid)
    return {"status": "ok", "user_id": uid, "display_name": req.display_name.strip() or uid}


@app.post("/api/session/start")
def start_session(req: SessionStartRequest):
    ensure_user(req.user_id)
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, user_id, created_at) VALUES (?, ?, ?)",
            (req.session_id, req.user_id, now),
        )
        due_reminders = conn.execute(
            "SELECT id, scheduled_time, message FROM reminders WHERE user_id = ? AND delivered = 0",
            (req.user_id,),
        ).fetchall()
        conn.commit()

    memories = fetch_top_memories(req.user_id, TOP_K_MEMORIES)
    if memories:
        latest = memories[0]
        greeting = (
            f"{DISCLAIMER_TEXT}\n\n"
            f"안녕하세요({req.user_id}), 다시 찾아와 주셔서 반가워요. 지난 대화에서 '{', '.join(latest['key_topics'])}' 이야기를 나눴던 기억이 있어요. "
            f"({latest['summary']}) 오늘 마음은 어떠신가요?"
        )
    else:
        greeting = (
            f"{DISCLAIMER_TEXT}\n\n"
            f"안녕하세요({req.user_id}), 장기 기억 기반 AI 카운슬러입니다. 오늘 어떤 이야기를 나누고 싶으신가요?"
        )

    if due_reminders:
        rem_lines = "\n".join(f"- [{r['scheduled_time']}] {r['message']}" for r in due_reminders)
        greeting += f"\n\n[예약된 알림]\n{rem_lines}"

    return {"session_id": req.session_id, "greeting": greeting, "memories_loaded": len(memories)}


@app.post("/api/session/end")
def end_session(req: SessionEndRequest):
    mem = summarize_and_save_memory(req.user_id, req.session_id)
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute("UPDATE sessions SET ended_at = ? WHERE session_id = ?", (now, req.session_id))
        conn.commit()
    return {"status": "ended", "memory": mem}


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="메시지를 입력해 주세요.")

    ensure_user(req.user_id)
    masked_msg, pii_changed = mask_pii(req.message)
    is_crisis = detect_crisis(masked_msg)
    emotions, persona = analyze_emotions_and_persona(masked_msg)
    now = datetime.now().isoformat()

    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, user_id, created_at) VALUES (?, ?, ?)",
            (req.session_id, req.user_id, now),
        )
        conn.execute(
            """
            INSERT INTO messages (session_id, user_id, role, content, persona, emotions_json, pii_masked, created_at)
            VALUES (?, ?, 'user', ?, ?, ?, ?, ?)
            """,
            (
                req.session_id,
                req.user_id,
                masked_msg,
                persona,
                json.dumps(emotions, ensure_ascii=False),
                1 if pii_changed else 0,
                now,
            ),
        )
        conn.commit()

    memories = fetch_top_memories(req.user_id, TOP_K_MEMORIES)
    recent_msgs = fetch_recent_messages(req.session_id, SHORT_TERM_TURNS * 2)

    memory_block = "\n".join(
        f"- [{m['created_at'][:10]}] {m['summary']} (주제: {', '.join(m['key_topics'])})"
        for m in memories
    ) or "없음"

    system_prompt = (
        "당신은 사용자의 과거 대화 기억을 참고해 따뜻하고 차분하게 대화하는 AI 카운슬러입니다.\n"
        "절대 전문 의료·심리 치료를 대체한다고 주장하지 마세요.\n"
        f"현재 응답 모드(persona): {persona}\n\n"
        f"[장기 기억(상위 {TOP_K_MEMORIES}개)]\n{memory_block}"
    )

    llm_messages = [{"role": "system", "content": system_prompt}]
    for m in recent_msgs:
        if m["role"] in ("user", "assistant"):
            llm_messages.append({"role": m["role"], "content": m["content"]})

    def event_generator():
        meta_payload = json.dumps(
            {
                "type": "meta",
                "persona": persona,
                "emotions": emotions,
                "pii_masked": pii_changed,
                "crisis_detected": is_crisis,
            },
            ensure_ascii=False,
        )
        yield f"data: {meta_payload}\n\n"

        full_reply = []

        if is_crisis:
            crisis_reply = (
                "지금 마음이 많이 무겁고 감당하기 어려운 순간이신 것 같아요. "
                "혼자서 버티려 하지 마시고 지금 바로 전문가나 주변의 도움을 받으셨으면 좋겠습니다.\n"
                "- 자살예방상담전화: 109 (24시간)\n"
                "- 정신건강상담전화: 1577-0199\n"
                "- 청소년상담복지개발원: 1388"
            )
            full_reply.append(crisis_reply)
            yield f"data: {json.dumps({'type': 'token', 'content': crisis_reply}, ensure_ascii=False)}\n\n"
        elif not client:
            demo_reply = build_demo_reply(masked_msg, persona, memories, recent_msgs)
            for ch in demo_reply:
                full_reply.append(ch)
                yield f"data: {json.dumps({'type': 'token', 'content': ch}, ensure_ascii=False)}\n\n"
        else:
            try:
                stream = client.chat.completions.create(
                    model=MODEL_NAME,
                    temperature=0.7 if persona == "empathetic" else 0.5,
                    stream=True,
                    messages=llm_messages,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices and chunk.choices[0].delta else None
                    if delta:
                        full_reply.append(delta)
                        yield f"data: {json.dumps({'type': 'token', 'content': delta}, ensure_ascii=False)}\n\n"
            except Exception as e:
                fallback = build_demo_reply(masked_msg, persona, memories, recent_msgs)
                msg = f"{fallback}\n\n(참고: API 호출 오류로 데모 응답으로 대체됨 - {e})"
                full_reply.append(msg)
                yield f"data: {json.dumps({'type': 'token', 'content': msg}, ensure_ascii=False)}\n\n"

        final_text = "".join(full_reply)
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, user_id, role, content, persona, emotions_json, pii_masked, created_at)
                VALUES (?, ?, 'assistant', ?, ?, ?, 0, ?)
                """,
                (
                    req.session_id,
                    req.user_id,
                    final_text,
                    persona,
                    json.dumps(emotions, ensure_ascii=False),
                    datetime.now().isoformat(),
                ),
            )
            user_turn_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ? AND role = 'user'",
                (req.session_id,),
            ).fetchone()["cnt"]
            conn.commit()

        summary_created = None
        if user_turn_count % SUMMARY_EVERY_TURNS == 0:
            summary_created = summarize_and_save_memory(req.user_id, req.session_id)

        yield f"data: {json.dumps({'type': 'done', 'summary_created': summary_created is not None}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/dashboard")
def get_dashboard(user_id: str = "user_001", q: str = ""):
    with get_conn() as conn:
        msg_rows = conn.execute(
            """
            SELECT id, session_id, role, content, persona, emotions_json, pii_masked, created_at
            FROM messages
            WHERE user_id = ? AND role = 'user'
            ORDER BY id ASC
            """,
            (user_id,),
        ).fetchall()

    turn_emotions = []
    for idx, r in enumerate(msg_rows, start=1):
        em = json.loads(r["emotions_json"] or "{}")
        turn_emotions.append(
            {
                "turn": idx,
                "sadness": em.get("sadness", 0.0),
                "anxiety": em.get("anxiety", 0.0),
                "anger": em.get("anger", 0.0),
                "persona": r["persona"],
                "created_at": r["created_at"],
            }
        )

    memories = fetch_top_memories(user_id, limit=50, query=q)
    return {
        "user_id": user_id,
        "turn_emotions": turn_emotions,
        "memories": memories,
    }


@app.put("/api/memories/{memory_id}")
def update_memory(memory_id: int, req: MemoryUpdateRequest):
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE memories SET summary = ?, key_topics_json = ? WHERE id = ?",
            (req.summary.strip(), json.dumps(req.key_topics, ensure_ascii=False), memory_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="기억을 찾을 수 없습니다.")
    export_json_backup()
    return {"status": "updated", "id": memory_id}


@app.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: int):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="기억을 찾을 수 없습니다.")
    export_json_backup()
    return {"status": "deleted", "id": memory_id}


@app.get("/api/reminders")
def list_reminders(user_id: str = "user_001"):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, user_id, scheduled_time, message, delivered, created_at FROM reminders WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return {"reminders": [dict(r) for r in rows]}


@app.post("/api/reminders")
def create_reminder(req: ReminderCreateRequest):
    now = datetime.now().isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO reminders (user_id, scheduled_time, message, delivered, created_at) VALUES (?, ?, ?, 0, ?)",
            (req.user_id, req.scheduled_time.strip(), req.message.strip(), now),
        )
        conn.commit()
        rid = cur.lastrowid
    return {"status": "created", "id": rid}