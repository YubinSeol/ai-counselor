import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
ASSETS_DIR = FRONTEND_DIR / "assets"
DB_PATH = PROJECT_ROOT / "counselor.db"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="장기 기억 기반 AI 카운슬러")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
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
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sadness REAL DEFAULT 0.0,
                anxiety REAL DEFAULT 0.0,
                anger REAL DEFAULT 0.0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                session_id TEXT,
                summary TEXT NOT NULL,
                key_topics_json TEXT NOT NULL,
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
                created_at TEXT NOT NULL
            )
            """
        )
        cur = conn.execute("SELECT COUNT(*) AS cnt FROM users")
        if cur.fetchone()["cnt"] == 0:
            conn.execute(
                "INSERT INTO users (user_id, display_name, created_at) VALUES (?, ?, ?)",
                ("user_001", "기본 사용자", datetime.now().isoformat()),
            )
        conn.commit()


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def serve_index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html 파일이 없습니다.")
    return FileResponse(str(index_file))


class UserCreateRequest(BaseModel):
    user_id: str
    display_name: Optional[str] = None


class SessionRequest(BaseModel):
    user_id: str
    session_id: str


class ChatRequest(BaseModel):
    user_id: str
    session_id: str
    message: str


class MemoryUpdateRequest(BaseModel):
    summary: str
    key_topics: List[str] = []


class ReminderCreateRequest(BaseModel):
    user_id: str
    scheduled_time: str
    message: str


def analyze_emotions(text: str) -> Dict[str, float]:
    t = text.strip()
    sadness = 0.12
    anxiety = 0.15
    anger = 0.08

    if any(k in t for k in ["우울", "슬프", "막막", "지쳐", "힘들", "눈물", "외로", "허무", "그냥 그래서"]):
        sadness = min(0.95, sadness + 0.45)
    if any(k in t for k in ["불안", "걱정", "초조", "떨려", "두려", "압박", "어떡하", "망할"]):
        anxiety = min(0.95, anxiety + 0.48)
    if any(k in t for k in ["화나", "짜증", "열받", "억울", "답답", "엉뚱", "이상하", "싫어"]):
        anger = min(0.95, anger + 0.45)

    return {
        "sadness": round(sadness, 2),
        "anxiety": round(anxiety, 2),
        "anger": round(anger, 2),
    }


def select_persona(emotions: Dict[str, float]) -> str:
    if emotions["anger"] >= 0.45:
        return "calm_grounding"
    if emotions["anxiety"] >= 0.45:
        return "steady_reassuring"
    if emotions["sadness"] >= 0.45:
        return "warm_empathetic"
    return "friendly_companion"


def get_recent_turns(user_id: str, session_id: str, limit: int = 8) -> List[Dict[str, str]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE user_id = ? AND session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, session_id, limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def get_user_memories(user_id: str, query: str = "") -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if query:
            rows = conn.execute(
                """
                SELECT id, user_id, session_id, summary, key_topics_json, created_at
                FROM memories
                WHERE user_id = ? AND (summary LIKE ? OR key_topics_json LIKE ?)
                ORDER BY id DESC
                """,
                (user_id, f"%{query}%", f"%{query}%"),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, user_id, session_id, summary, key_topics_json, created_at
                FROM memories
                WHERE user_id = ?
                ORDER BY id DESC
                """,
                (user_id,),
            ).fetchall()

    result = []
    for r in rows:
        try:
            topics = json.loads(r["key_topics_json"])
        except Exception:
            topics = []
        result.append(
            {
                "id": r["id"],
                "user_id": r["user_id"],
                "session_id": r["session_id"],
                "summary": r["summary"],
                "key_topics": topics,
                "created_at": r["created_at"],
            }
        )
    return result


def build_natural_fallback_reply(
    user_message: str,
    recent_turns: List[Dict[str, str]],
    memories: List[Dict[str, Any]],
    emotions: Dict[str, float],
) -> str:
    msg = user_message.strip()
    prev_assistant = ""
    for item in reversed(recent_turns[:-1]):
        if item["role"] == "assistant":
            prev_assistant = item["content"]
            break

    # 직전 답변에 대한 불만이나 엉뚱하다는 피드백이 온 경우 자연스럽게 수용
    if any(k in msg for k in ["엉뚱", "이상한 대답", "동문서답", "말을 못 알아", "답변이 이상"]):
        apology = "아, 내가 앞뒤 맥락을 놓치고 엉뚱하게 답했나 봐. 미안해!"
        if prev_assistant:
            return f"{apology} 방금 네 말에 바로 이어지지 않았지. 지금 다시 편하게 말해 줄래? 내가 잘 듣고 맞춰서 대답할게."
        return f"{apology} 지금 네가 하고 싶은 얘기를 편하게 다시 꺼내 줘. 억지 질문 말고 네 흐름대로 들어볼게."

    # 이유 없이 막막하거나 답답하다는 표현
    if "그냥 그래서" in msg or ("그냥" in msg and len(msg) <= 12):
        return "말로 딱 집어 설명하기 힘든 날도 있잖아. 이유를 굳이 억지로 찾지 않아도 괜찮아. 요즘 몸이나 마음이 좀 무거운 편이야, 아니면 그냥 멍하니 풀고 싶은 느낌이야?"

    if any(k in msg for k in ["인생이 막막", "막막해", "답답해", "앞날"]):
        return "앞이 안 보이고 막막할 때면 이것저것 한꺼번에 무겁게 느껴지지. 당장 거창한 답을 내리려 하기보다, 오늘 하루 중에 제일 신경 쓰이는 일 하나만 꼽아볼까? 아니면 그냥 지금 기분만 털어놔도 좋아."

    if emotions["anger"] >= 0.45:
        return "속상하거나 짜증 날 만한 일이 있었구나. 억지로 마음을 누르기보다 왜 그렇게 거슬렸는지 편하게 풀어내 봐. 옆에서 같이 들어줄게."

    if emotions["anxiety"] >= 0.45:
        return "마음이 분주하고 불안할 때는 생각만 굴리다 보면 더 커 보이곤 하더라. 지금 제일 걱정되는 게 뭔지 한 줄로만 적어봐도 좋아. 같이 차근차근 정리해 보자."

    if emotions["sadness"] >= 0.45:
        return "기분이 가라앉고 마음이 쓰일 때는 괜히 더 지치기 쉽지. 오늘 버티느라 애썼어. 지금 당장 위로가 필요한 쪽인지, 그냥 조용히 이야기하고 싶은 쪽인지 편한 대로 말해 줘."

    if memories:
        latest_topic = (memories[0].get("key_topics") or ["지난 이야기"])[0]
        return f"그 얘기 들으니까 {latest_topic} 쪽 고민도 이어지는 느낌이야. 지금은 어떤 쪽 마음이 더 크게 자리 잡고 있어?"

    return "응, 듣고 있어. 지금 그 상황에서 제일 크게 남는 생각이나 기분이 어떤 쪽이야?"


def generate_counselor_reply(
    user_id: str,
    session_id: str,
    user_message: str,
    emotions: Dict[str, float],
    persona: str,
) -> str:
    recent_turns = get_recent_turns(user_id=user_id, session_id=session_id, limit=8)
    memories = get_user_memories(user_id=user_id)[:3]

    memory_lines = [f"- ({', '.join(m.get('key_topics') or [])}) {m['summary']}" for m in memories]
    memory_context = "\n".join(memory_lines) if memory_lines else "없음"

    system_prompt = (
        "너는 사용자의 감정을 세심하게 살피고 자연스럽게 대화하는 AI 카운슬러야.\n"
        "규칙:\n"
        "1. 기계적인 상담 템플릿이나 'OO 흐름에서 OO라고 말씀해 주셨군요' 같은 어색한 반복 표현을 절대 쓰지 마.\n"
        "2. 사용자의 직전 발화와 대화 맥락을 자연스럽게 이어받고, 사용자가 답답함이나 불만을 표현하면 솔직하게 인정하고 맞춰줘.\n"
        "3. 한 번에 질문을 여러 개 쏟아내지 말고, 부드럽고 사람다운 구어체 한국어로 2~4문장 내외로 답해.\n"
        f"4. 현재 추천 말투 모드: {persona} (감정 수치: 슬픔={emotions['sadness']}, 불안={emotions['anxiety']}, 분노={emotions['anger']}).\n"
        f"5. 참고할 장기 기억:\n{memory_context}"
    )

    # OpenAI API 키가 설정되어 있으면 실제 LLM 호출 시도
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            from urllib import request

            payload = {
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [{"role": "system", "content": system_prompt}] + recent_turns,
                "temperature": 0.75,
            }
            req = request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            with request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"].strip()
                if content:
                    return content
        except Exception:
            pass

    return build_natural_fallback_reply(
        user_message=user_message,
        recent_turns=recent_turns,
        memories=memories,
        emotions=emotions,
    )


@app.get("/api/users")
def list_users() -> Dict[str, Any]:
    with get_conn() as conn:
        rows = conn.execute("SELECT user_id, display_name, created_at FROM users ORDER BY rowid ASC").fetchall()
    return {"users": [dict(r) for r in rows]}


@app.post("/api/users")
def create_or_update_user(req: UserCreateRequest) -> Dict[str, Any]:
    uid = req.user_id.strip()
    if not uid:
        raise HTTPException(status_code=400, detail="user_id가 필요합니다.")
    name = (req.display_name or uid).strip()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO users (user_id, display_name, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET display_name = excluded.display_name
            """,
            (uid, name, datetime.now().isoformat()),
        )
        conn.commit()
    return {"ok": True, "user_id": uid, "display_name": name}


@app.post("/api/session/start")
def start_session(req: SessionRequest) -> Dict[str, Any]:
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users (user_id, display_name, created_at) VALUES (?, ?, ?)",
            (req.user_id, req.user_id, datetime.now().isoformat()),
        )
        conn.commit()

    memories = get_user_memories(req.user_id)
    if memories:
        topics = []
        for m in memories[:2]:
            topics.extend(m.get("key_topics") or [])
        topic_str = ", ".join(dict.fromkeys(topics)) if topics else "지난 이야기"
        greeting = f"안녕하세요 {req.user_id}님, 다시 찾아와 주셔서 반가워요. 예전에 '{topic_str}' 쪽 이야기를 나눴던 기억이 있어요. 오늘은 어떤 마음이 드시나요?"
    else:
        greeting = f"안녕하세요 {req.user_id}님! 오늘 마음속에 걸리는 일이나 편하게 꺼내고 싶은 이야기가 있다면 천천히 들려주세요."

    return {
        "session_id": req.session_id,
        "memories_loaded": len(memories),
        "greeting": greeting,
    }


@app.post("/api/session/end")
def end_session(req: SessionRequest) -> Dict[str, Any]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE user_id = ? AND session_id = ?
            ORDER BY id ASC
            """,
            (req.user_id, req.session_id),
        ).fetchall()

    user_texts = [r["content"] for r in rows if r["role"] == "user"]
    if not user_texts:
        return {"ok": True, "saved": False, "message": "저장할 사용자 대화가 없습니다."}

    joined = " / ".join(user_texts[-4:])
    topics = ["감정 정리", "일상 고민"]
    if any("불안" in t or "걱정" in t or "막막" in t for t in user_texts):
        topics.append("불안·진로")
    if any("업무" in t or "일" in t or "공부" in t for t in user_texts):
        topics.append("일·학업")

    summary = f"세션({req.session_id})에서 '{joined[:90]}' 주제로 마음을 나누고 정리했습니다."
    now = datetime.now().isoformat()

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO memories (user_id, session_id, summary, key_topics_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (req.user_id, req.session_id, summary, json.dumps(list(dict.fromkeys(topics)), ensure_ascii=False), now),
        )
        conn.commit()

    return {"ok": True, "saved": True, "summary": summary}


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="메시지가 비어 있습니다.")

    emotions = analyze_emotions(msg)
    persona = select_persona(emotions)
    now = datetime.now().isoformat()

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO messages (user_id, session_id, role, content, sadness, anxiety, anger, created_at)
            VALUES (?, ?, 'user', ?, ?, ?, ?, ?)
            """,
            (req.user_id, req.session_id, msg, emotions["sadness"], emotions["anxiety"], emotions["anger"], now),
        )
        conn.commit()

    reply_text = generate_counselor_reply(
        user_id=req.user_id,
        session_id=req.session_id,
        user_message=msg,
        emotions=emotions,
        persona=persona,
    )

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO messages (user_id, session_id, role, content, sadness, anxiety, anger, created_at)
            VALUES (?, ?, 'assistant', ?, 0.0, 0.0, 0.0, ?)
            """,
            (req.user_id, req.session_id, reply_text, datetime.now().isoformat()),
        )
        conn.commit()

    def event_generator():
        meta_payload = {
            "type": "meta",
            "persona": persona,
            "emotions": emotions,
        }
        yield f"data: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"

        chunk_size = 6
        for idx in range(0, len(reply_text), chunk_size):
            token_payload = {
                "type": "token",
                "content": reply_text[idx : idx + chunk_size],
            }
            yield f"data: {json.dumps(token_payload, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/dashboard")
def get_dashboard(user_id: str = Query(...), q: str = Query("")) -> Dict[str, Any]:
    with get_conn() as conn:
        turn_rows = conn.execute(
            """
            SELECT id, session_id, sadness, anxiety, anger, created_at
            FROM messages
            WHERE user_id = ? AND role = 'user'
            ORDER BY id ASC
            """,
            (user_id,),
        ).fetchall()

    turn_emotions = [
        {
            "id": r["id"],
            "session_id": r["session_id"],
            "sadness": r["sadness"],
            "anxiety": r["anxiety"],
            "anger": r["anger"],
            "created_at": r["created_at"],
        }
        for r in turn_rows
    ]
    memories = get_user_memories(user_id=user_id, query=q.strip())
    return {"turn_emotions": turn_emotions, "memories": memories}


@app.put("/api/memories/{memory_id}")
def update_memory(memory_id: int, req: MemoryUpdateRequest) -> Dict[str, Any]:
    with get_conn() as conn:
        cur = conn.execute(
            """
            UPDATE memories
            SET summary = ?, key_topics_json = ?
            WHERE id = ?
            """,
            (req.summary.strip(), json.dumps(req.key_topics, ensure_ascii=False), memory_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="해당 기억을 찾을 수 없습니다.")
    return {"ok": True, "id": memory_id}


@app.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: int) -> Dict[str, Any]:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="해당 기억을 찾을 수 없습니다.")
    return {"ok": True, "id": memory_id}


@app.get("/api/reminders")
def list_reminders(user_id: str = Query(...)) -> Dict[str, Any]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, scheduled_time, message, created_at
            FROM reminders
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
    return {"reminders": [dict(r) for r in rows]}


@app.post("/api/reminders")
def create_reminder(req: ReminderCreateRequest) -> Dict[str, Any]:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO reminders (user_id, scheduled_time, message, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (req.user_id, req.scheduled_time.strip(), req.message.strip(), datetime.now().isoformat()),
        )
        conn.commit()
    return {"ok": True}