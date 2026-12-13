import hashlib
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

    if any(k in t for k in ["우울", "슬프", "막막", "지쳐", "힘들", "눈물", "외로", "허무", "그냥 그래서", "안 풀려", "헛수고"]):
        sadness = min(0.95, sadness + 0.45)
    if any(k in t for k in ["불안", "걱정", "초조", "떨려", "두려", "압박", "어떡하", "망할", "잘 안 풀려", "마음대로 되지가"]):
        anxiety = min(0.95, anxiety + 0.45)
    if any(k in t for k in ["화나", "짜증", "열받", "억울", "답답", "엉뚱", "이상하", "반말", "싫어", "헛소리", "이미 말했어"]):
        anger = min(0.95, anger + 0.50)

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


def _pick_variant(seed_key: str, options: List[str], recent_turns: List[Dict[str, str]]) -> str:
    used_replies = {t["content"] for t in recent_turns if t["role"] == "assistant"}
    unused = [opt for opt in options if opt not in used_replies]
    pool = unused if unused else options
    digest = hashlib.md5(seed_key.encode("utf-8")).hexdigest()
    idx = int(digest[:8], 16) % len(pool)
    return pool[idx]


def build_natural_fallback_reply(
    user_message: str,
    recent_turns: List[Dict[str, str]],
    memories: List[Dict[str, Any]],
    emotions: Dict[str, float],
) -> str:
    msg = user_message.strip()
    turn_count = sum(1 for t in recent_turns if t["role"] == "user")
    seed = f"{turn_count}:{msg}:{len(recent_turns)}"

    # 1. 말투 지적
    if any(k in msg for k in ["반말", "존댓말", "말투"]):
        return _pick_variant(
            seed,
            [
                "죄송해요, 말투가 거슬리게 들렸네요. 앞으로 차분한 존댓말로 이어갈게요. 지금 가장 걸리는 부분부터 편하게 말씀해 주세요.",
                "앗, 제가 말투를 신경 쓰지 못했네요. 정중한 존댓말로 맞춰 드릴게요. 아까 하시던 이야기 이어서 들려주시겠어요?",
            ],
            recent_turns,
        )

    # 2. 이미 말했는데 못 알아듣거나 답답하다는 반응
    if any(k in msg for k in ["이미 말했어", "아까 말했", "똑같은 말", "헛소리", "엉뚱", "이상한 대답", "동문서답", "말을 못 알아"]):
        return _pick_variant(
            seed,
            [
                "맞아요, 제가 앞선 말씀을 제대로 못 받아치고 빙빙 돌았네요. 죄송해요. 지금 제일 답답한 핵심 한 가지만 짚어 주시면 그에 맞춰 바로 이야기해 볼게요.",
                "제 대답이 자꾸 겉돌아서 더 힘드셨겠어요. 미안합니다. 억지로 질문을 이어가기보다, 지금 원하시는 방향이 뭔지 편하게 말씀해 주세요.",
                "그렇게 느끼셨다면 제 반응이 부족했던 거예요. 죄송해요. 지금은 해결책보다 그냥 속상한 마음만 털어놓고 싶으신가요?",
            ],
            recent_turns,
        )

    # 3. 애써 했는데 안 풀리거나 헛수고 같다는 느낌
    if any(k in msg for k in ["헛수고", "마음대로 되지가", "내 마음대로", "노력이", "안 풀려", "꼬였어"]):
        return _pick_variant(
            seed,
            [
                "공들인 만큼 결과가 안 따라오면 애쓴 시간까지 아깝고 허탈하죠. 지금 가장 발목을 잡는 지점이 어디쯤인지 같이 들여다볼까요?",
                "힘을 쏟았는데도 자꾸 어긋나면 금방 지치게 되더라고요. 지금은 잠깐 손을 떼고 숨을 고르는 게 나을까요, 아니면 한 가지만 더 손봐 볼까요?",
                "열심히 하려던 마음이 컸던 만큼 실망도 크게 오셨겠어요. 지금 당장 제일 부담스러운 일 하나만 꼽아 보실래요?",
            ],
            recent_turns,
        )

    # 4. 막막함 / 이유 없는 답답함
    if "그냥 그래서" in msg or ("그냥" in msg and len(msg) <= 12):
        return _pick_variant(
            seed,
            [
                "딱 꼬집어 말하기 어려운 기분일 때도 있죠. 오늘은 이유를 정리하기보다 가볍게 이야기 나누는 쪽이 편하실까요?",
                "말로 설명하기 애매한 날도 있잖아요. 억지로 원인을 찾지 않으셔도 괜찮아요. 지금 몸이나 마음이 좀 무거운 편이신가요?",
            ],
            recent_turns,
        )

    if any(k in msg for k in ["인생이 막막", "막막해", "답답해", "앞날"]):
        return _pick_variant(
            seed,
            [
                "앞이 흐릿하게 느껴질 때는 이것저것 한꺼번에 무겁게 다가오곤 해요. 오늘 하루 중에 제일 신경 쓰이는 일 하나부터 꺼내 보실래요?",
                "막막함이 쌓이면 어디서부터 손대야 할지부터 감이 안 잡히죠. 지금은 큰 계획보다 눈앞에 놓인 작은 일 하나만 같이 짚어볼까요?",
            ],
            recent_turns,
        )

    # 5. 감정 수치 기반 응답 (반복 방지 옵션 풀 사용)
    if emotions["anger"] >= 0.45:
        return _pick_variant(
            seed,
            [
                "화가 나고 답답한 마음이 컸겠어요. 억지로 누르지 마시고 어떤 점이 제일 거슬리셨는지 편하게 말씀해 주세요.",
                "속이 부글거리거나 찝찝할 때가 있죠. 지금 가장 먼저 풀고 싶은 감정이 어떤 쪽인지 들려주세요.",
            ],
            recent_turns,
        )

    if emotions["anxiety"] >= 0.45:
        return _pick_variant(
            seed,
            [
                "불안한 마음이 올라오면 생각이 자꾸 커지더라고요. 지금 제일 걱정되는 점 한 가지만 말씀해 주셔도 함께 정리해 볼 수 있어요.",
                "마음이 조급하고 불안할 때는 한 걸음만 물러서서 보는 것도 도움이 되곤 해요. 지금 가장 마음에 걸리는 건 무엇인가요?",
            ],
            recent_turns,
        )

    if emotions["sadness"] >= 0.45:
        return _pick_variant(
            seed,
            [
                "기분이 가라앉고 마음이 쓰일 때엔 괜히 더 지치기 쉬워요. 오늘 버티느라 애쓰셨어요. 지금은 위로가 필요한 쪽이신가요?",
                "마음이 허전하거나 무거울 때는 혼자 끌어안기보다 털어놓는 것만으로도 조금 나아질 때가 있어요. 지금 어떤 기분이 가장 크신가요?",
            ],
            recent_turns,
        )

    memory_hint = ""
    if memories and turn_count <= 2:
        topic = (memories[0].get("key_topics") or ["지난 이야기"])[0]
        memory_hint = f" 예전에 나눴던 '{topic}' 이야기도 함께 떠오르네요."

    return _pick_variant(
        seed,
        [
            f"네, 듣고 있어요.{memory_hint} 그 일과 관련해서 지금 가장 신경 쓰이는 부분이 어떤 쪽인가요?",
            f"천천히 말씀해 주세요.{memory_hint} 지금 상황에서 제일 크게 남는 생각은 무엇인가요?",
            f"이야기해 주셔서 고마워요.{memory_hint} 지금은 이 문제를 어떻게 풀어가고 싶으신가요?",
        ],
        recent_turns,
    )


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
        "1. 항상 부드럽고 정중한 존댓말 한국어를 사용해.\n"
        "2. 기계적인 상담 템플릿이나 같은 문장 패턴 반복을 절대 쓰지 마.\n"
        "3. 사용자의 직전 발화와 대화 맥락을 자연스럽게 이어받고, 사용자가 답답함이나 불만을 표현하면 먼저 사과하고 바로잡아.\n"
        "4. 한 번에 질문을 여러 개 쏟아내지 말고, 따뜻하고 자연스럽게 2~4문장 내외로 답해.\n"
        f"5. 현재 추천 말투 모드: {persona} (감정 수치: 슬픔={emotions['sadness']}, 불안={emotions['anxiety']}, 분노={emotions['anger']}).\n"
        f"6. 참고할 장기 기억:\n{memory_context}"
    )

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