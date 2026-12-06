"""Веб-интерфейс ИИ-консультанта МТС EnergyTool с режимом отладки, историей сессий и сбором заявок.
Запуск: uvicorn app:app --host 0.0.0.0 --port 8080
"""

import json
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import solution as core

DB_PATH = Path(os.getenv("DATA_DIR", "data")) / "energytool_sessions.db"
CRM_WEBHOOK_URL = os.getenv("CRM_WEBHOOK_URL", "").strip()

app = FastAPI(title="МТС EnergyTool AI Consultant", version="1.0.0")

KB_STATE = {
    "chunks": [],
    "bm25": None,
    "vectors": None,
}


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT,
                updated_at TEXT,
                lead_name TEXT DEFAULT '',
                lead_phone TEXT DEFAULT '',
                lead_company TEXT DEFAULT '',
                lead_summary TEXT DEFAULT '',
                lead_ready INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                created_at TEXT,
                latency_ms INTEGER DEFAULT 0,
                retrieval_ms INTEGER DEFAULT 0,
                llm_ms INTEGER DEFAULT 0,
                sources_json TEXT DEFAULT '[]'
            )
        """)


@app.on_event("startup")
def on_startup():
    init_db()
    kb_path = core.find_file("knowledge-base.zip", "knowledge_base.zip", "kb.zip")
    chunks = core.load_and_chunk_kb(kb_path)
    bm25 = core.BM25Index(chunks)
    vectors = None
    if core.BASE_URL and core.EMB_KEY:
        try:
            with httpx.Client(timeout=45.0) as client:
                vectors = core.compute_embeddings(client, [c["text"] for c in chunks], batch_size=32)
        except Exception:
            vectors = None
    KB_STATE["chunks"] = chunks
    KB_STATE["bm25"] = bm25
    KB_STATE["vectors"] = vectors


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


PHONE_RE = re.compile(r"(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}")
COMPANY_RE = re.compile(
    r"(?:ООО|АО|ПАО|ЗАО|ИП|компания|предприятие|завод|сеть)\s+[«\"']?([А-Яа-яЁёA-Za-z0-9\-\s]{2,35})[»\"']?",
    re.IGNORECASE,
)
NAME_RE = re.compile(r"(?:меня зовут|фио|контакт|я\s+—)\s*([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){1,2})", re.IGNORECASE)


def update_lead_state(session_id: str, history: List[dict]):
    user_text = " | ".join(m["content"] for m in history if m["role"] == "user")
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT lead_name, lead_phone, lead_company, lead_summary, lead_ready FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return {}
        name, phone, company, summary, prev_ready = row

    m_phone = PHONE_RE.search(user_text)
    if m_phone:
        phone = m_phone.group(0).strip()

    m_comp = COMPANY_RE.search(user_text)
    if m_comp:
        company = m_comp.group(0).strip()

    m_name = NAME_RE.search(user_text)
    if m_name:
        name = m_name.group(1).strip()

    user_goals = [m["content"] for m in history if m["role"] == "user"]
    summary = "Запросы клиента: " + "; ".join(user_goals[:5])[:400]
    lead_ready = 1 if (phone and (name or company)) else 0

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """UPDATE sessions
               SET lead_name=?, lead_phone=?, lead_company=?, lead_summary=?, lead_ready=?, updated_at=?
               WHERE session_id=?""",
            (name, phone, company, summary, lead_ready, datetime.now().isoformat(timespec="seconds"), session_id),
        )

    lead_payload = {
        "session_id": session_id,
        "name": name,
        "phone": phone,
        "company": company,
        "summary": summary,
        "ready": bool(lead_ready),
    }

    if lead_ready and not prev_ready and CRM_WEBHOOK_URL:
        try:
            httpx.post(CRM_WEBHOOK_URL, json=lead_payload, timeout=5.0)
        except Exception:
            pass

    return lead_payload


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "chunks_loaded": len(KB_STATE["chunks"]),
        "vectors_ready": KB_STATE["vectors"] is not None,
    }


@app.post("/api/session/new")
def create_session():
    sid = str(uuid.uuid4())[:8]
    now = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, created_at, updated_at) VALUES (?, ?, ?)",
            (sid, now, now),
        )
    return {"session_id": sid, "created_at": now}


@app.get("/api/sessions")
def list_sessions():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """SELECT s.session_id, s.created_at, s.updated_at, s.lead_name, s.lead_phone,
                      s.lead_company, s.lead_summary, s.lead_ready, COUNT(m.id) as msg_count
               FROM sessions s
               LEFT JOIN messages m ON s.session_id = m.session_id
               GROUP BY s.session_id
               ORDER BY s.updated_at DESC"""
        ).fetchall()
    return [
        {
            "session_id": r[0],
            "created_at": r[1],
            "updated_at": r[2],
            "lead_name": r[3],
            "lead_phone": r[4],
            "lead_company": r[5],
            "lead_summary": r[6],
            "lead_ready": bool(r[7]),
            "msg_count": r[8],
        }
        for r in rows
    ]


@app.get("/api/session/{session_id}")
def get_session(session_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        s_row = conn.execute(
            "SELECT session_id, created_at, updated_at, lead_name, lead_phone, lead_company, lead_summary, lead_ready "
            "FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not s_row:
            raise HTTPException(status_code=404, detail="Сессия не найдена")
        m_rows = conn.execute(
            "SELECT role, content, created_at, latency_ms, retrieval_ms, llm_ms, sources_json "
            "FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()

    return {
        "session_id": s_row[0],
        "lead": {
            "name": s_row[3],
            "phone": s_row[4],
            "company": s_row[5],
            "summary": s_row[6],
            "ready": bool(s_row[7]),
        },
        "messages": [
            {
                "role": r[0],
                "content": r[1],
                "created_at": r[2],
                "latency_ms": r[3],
                "retrieval_ms": r[4],
                "llm_ms": r[5],
                "sources": json.loads(r[6] or "[]"),
            }
            for r in m_rows
        ],
    }


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    t_start = time.perf_counter()
    sid = req.session_id
    now = datetime.now().isoformat(timespec="seconds")

    with sqlite3.connect(DB_PATH) as conn:
        if not sid or not conn.execute("SELECT 1 FROM sessions WHERE session_id=?", (sid,)).fetchone():
            sid = str(uuid.uuid4())[:8]
            conn.execute(
                "INSERT INTO sessions (session_id, created_at, updated_at) VALUES (?, ?, ?)",
                (sid, now, now),
            )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
            (sid, req.message.strip(), now),
        )
        hist_rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id ASC",
            (sid,),
        ).fetchall()

    history = [{"role": r[0], "content": r[1]} for r in hist_rows]
    formatted_dialogue = "\n".join(
        ("Пользователь: " if m["role"] == "user" else "Ассистент: ") + m["content"]
        for m in history
    )

    t_ret0 = time.perf_counter()
    _, last_user, search_query = core.parse_dialogue(formatted_dialogue)

    if core.BASE_URL and core.LLM_KEY:
        with httpx.Client(timeout=60.0) as client:
            selected_chunks = core.retrieve_chunks(
                client, search_query, last_user, KB_STATE["chunks"], KB_STATE["bm25"], KB_STATE["vectors"]
            )
            retrieval_ms = int((time.perf_counter() - t_ret0) * 1000)

            t_llm0 = time.perf_counter()
            web_addon = (
                "\nЕсли клиент уже описал задачу и объект, в подходящий момент ненавязчиво предложи "
                "бесплатный предварительный расчёт или консультацию менеджера и попроси ФИО, телефон и компанию. "
                "Если клиент передал ФИО, телефон и компанию, поблагодари и выведи краткое резюме заявки."
            )
            ans = core.generate_answer(client, formatted_dialogue + web_addon, selected_chunks)
            llm_ms = int((time.perf_counter() - t_llm0) * 1000)
    else:
        selected_chunks = core.retrieve_chunks(
            None, search_query, last_user, KB_STATE["chunks"], KB_STATE["bm25"], None
        )
        retrieval_ms = int((time.perf_counter() - t_ret0) * 1000)
        llm_ms = 2
        ans = (
            "Найдены релевантные материалы БЗ: "
            + "; ".join(c["header"] for c in selected_chunks[:2])
            + ". (Для генерации через Qwen3.8-27B задайте переменные окружения LLM_BASE_URL и LLM_API_KEY)."
        )

    total_ms = int((time.perf_counter() - t_start) * 1000)
    sources_meta = [
        {"doc": c["doc"], "header": c["header"], "excerpt": c["text"][:320] + "..."}
        for c in selected_chunks
    ]

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO messages
               (session_id, role, content, created_at, latency_ms, retrieval_ms, llm_ms, sources_json)
               VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?)""",
            (sid, ans, datetime.now().isoformat(timespec="seconds"), total_ms, retrieval_ms, llm_ms, json.dumps(sources_meta, ensure_ascii=False)),
        )

    lead_info = update_lead_state(sid, history + [{"role": "assistant", "content": ans}])

    return {
        "session_id": sid,
        "answer": ans,
        "latency_ms": total_ms,
        "retrieval_ms": retrieval_ms,
        "llm_ms": llm_ms,
        "sources": sources_meta,
        "lead": lead_info,
    }


INDEX_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>МТС EnergyTool — ИИ-консультант</title>
<style>
  :root { --mts-red: #E30611; --bg: #F4F5F7; --card: #FFFFFF; --text: #1D2023; --muted: #626C77; }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); display: flex; height: 100vh; overflow: hidden; }
  .sidebar { width: 280px; background: #1D2023; color: #fff; display: flex; flex-direction: column; padding: 16px; }
  .brand { font-size: 18px; font-weight: 700; display: flex; align-items: center; gap: 8px; margin-bottom: 16px; }
  .brand span { background: var(--mts-red); padding: 3px 8px; border-radius: 6px; font-size: 13px; }
  .btn-new { background: var(--mts-red); color: #fff; border: none; padding: 11px; border-radius: 8px; font-weight: 600; cursor: pointer; margin-bottom: 14px; }
  .session-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .session-item { padding: 10px; border-radius: 8px; background: #2C3035; cursor: pointer; font-size: 13px; }
  .session-item.active { border-left: 4px solid var(--mts-red); background: #383D44; }
  .main { flex: 1; display: flex; flex-direction: column; }
  .topbar { height: 56px; background: var(--card); border-bottom: 1px solid #E2E5E9; display: flex; align-items: center; justify-content: space-between; padding: 0 20px; }
  .chat-box { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 76%; padding: 12px 16px; border-radius: 14px; line-height: 1.45; font-size: 14.5px; }
  .msg.user { align-self: flex-end; background: var(--mts-red); color: #fff; border-bottom-right-radius: 4px; }
  .msg.assistant { align-self: flex-start; background: var(--card); border: 1px solid #E2E5E9; border-bottom-left-radius: 4px; }
  .debug-meta { margin-top: 8px; padding-top: 8px; border-top: 1px dashed #CBD0D6; font-size: 12px; color: var(--muted); }
  .chip { display: inline-block; background: #EEF0F4; padding: 2px 7px; border-radius: 4px; margin: 2px 4px 2px 0; font-family: monospace; }
  .input-bar { padding: 14px 20px; background: var(--card); border-top: 1px solid #E2E5E9; display: flex; gap: 10px; }
  .input-bar input { flex: 1; padding: 12px 14px; border: 1px solid #CBD0D6; border-radius: 8px; font-size: 14px; }
  .input-bar button { background: var(--mts-red); color: #fff; border: none; padding: 0 22px; border-radius: 8px; font-weight: 600; cursor: pointer; }
  .debug-panel { width: 360px; background: var(--card); border-left: 1px solid #E2E5E9; padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
  .debug-panel.hidden { display: none; }
  .card { border: 1px solid #E2E5E9; border-radius: 10px; padding: 12px; background: #FAFBFD; font-size: 13px; }
  .card h4 { margin: 0 0 8px 0; font-size: 13.5px; color: var(--mts-red); }
</style>
</head>
<body>
  <div class="sidebar">
    <div class="brand"><span>МТС</span> EnergyTool AI</div>
    <button class="btn-new" onclick="startNewSession()">+ Новый диалог</button>
    <div style="font-size:12px;color:#9AA1A9;margin-bottom:6px;">История всех сессий:</div>
    <div id="sessionList" class="session-list"></div>
  </div>

  <div class="main">
    <div class="topbar">
      <div><strong>Консультант по энергоэффективности и учёту</strong> <span id="curSessionBadge" class="chip"></span></div>
      <label style="font-size:13.5px;cursor:pointer;">
        <input type="checkbox" id="debugToggle" checked onchange="toggleDebug()"> Режим отладки (RAG & Тайминги)
      </label>
    </div>
    <div id="chatBox" class="chat-box"></div>
    <div class="input-bar">
      <input id="msgInput" placeholder="Опишите задачу объекта (например: склад, счёт за свет вырос, хотим солнечную станцию)..." onkeydown="if(event.key==='Enter')sendMsg()">
      <button onclick="sendMsg()">Отправить</button>
    </div>
  </div>

  <div id="debugPanel" class="debug-panel">
    <div class="card">
      <h4>Карточка заявки менеджеру</h4>
      <div id="leadBox">ФИО: —<br>Телефон: —<br>Компания: —<br>Статус: <em>сбор контекста</em></div>
    </div>
    <div class="card">
      <h4>Последний ответ: метрики</h4>
      <div id="timingBox">Ожидание запроса...</div>
    </div>
    <div class="card">
      <h4>Использованные документы БЗ (RAG)</h4>
      <div id="sourcesBox">Фрагменты появятся после первого ответа.</div>
    </div>
  </div>

<script>
let currentSessionId = null;

function toggleDebug() {
  const on = document.getElementById('debugToggle').checked;
  document.getElementById('debugPanel').classList.toggle('hidden', !on);
  document.querySelectorAll('.debug-meta').forEach(el => el.style.display = on ? 'block' : 'none');
}

async function loadSessions() {
  const res = await fetch('/api/sessions');
  const list = await res.json();
  const box = document.getElementById('sessionList');
  box.innerHTML = list.map(s => `
    <div class="session-item ${s.session_id===currentSessionId?'active':''}" onclick="selectSession('${s.session_id}')">
      <div><strong>#${s.session_id}</strong> (${s.msg_count} сообщ.) ${s.lead_ready?'✅ Заявка':''}</div>
      <div style="color:#9AA1A9;font-size:11px;">${s.updated_at}</div>
    </div>
  `).join('');
}

async function startNewSession() {
  const res = await fetch('/api/session/new', {method:'POST'});
  const data = await res.json();
  await selectSession(data.session_id);
}

async function selectSession(sid) {
  currentSessionId = sid;
  document.getElementById('curSessionBadge').textContent = 'Сессия #' + sid;
  const res = await fetch('/api/session/' + sid);
  const data = await res.json();
  renderMessages(data.messages);
  renderLead(data.lead);
  await loadSessions();
}

function renderLead(lead) {
  if (!lead) return;
  document.getElementById('leadBox').innerHTML = `
    <b>ФИО:</b> ${lead.name || '—'}<br>
    <b>Телефон:</b> ${lead.phone || '—'}<br>
    <b>Компания:</b> ${lead.company || '—'}<br>
    <b>Резюме:</b> ${lead.summary || '—'}<br>
    <b>Статус:</b> ${lead.ready ? '<span style="color:green;font-weight:700;">Готова к отправке в CRM</span>' : 'В процессе консультации'}
  `;
}

function renderMessages(messages) {
  const box = document.getElementById('chatBox');
  const dbg = document.getElementById('debugToggle').checked;
  if (!messages.length) {
    box.innerHTML = `<div class="msg assistant">Здравствуйте! Я ИИ-консультант МТС EnergyTool. Помогу снизить затраты предприятия на электроэнергию, подобрать солнечную станцию, организовать учёт (АСКУЭ), распознавание показаний по фото или поиск потерь в сети. Какую задачу вы сейчас решаете?</div>`;
    return;
  }
  box.innerHTML = messages.map(m => {
    let meta = '';
    if (m.role === 'assistant') {
      const docs = (m.sources || []).map(s => `<span class="chip">${s.doc}</span>`).join('');
      meta = `<div class="debug-meta" style="display:${dbg?'block':'none'}">
        ⏱ Всего: <b>${m.latency_ms} мс</b> (RAG: ${m.retrieval_ms} мс | LLM: ${m.llm_ms} мс)<br>
        📄 Документы: ${docs || '—'}
      </div>`;
    }
    return `<div class="msg ${m.role}">${m.content}${meta}</div>`;
  }).join('');
  box.scrollTop = box.scrollHeight;
  const lastBot = [...messages].reverse().find(m => m.role === 'assistant');
  if (lastBot) updateDebugSidebar(lastBot);
}

function updateDebugSidebar(botMsg) {
  document.getElementById('timingBox').innerHTML = `
    Общее время: <b>${botMsg.latency_ms} мс</b><br>
    Поиск (BM25 + bge-m3 + Rerank): <b>${botMsg.retrieval_ms} мс</b><br>
    Генерация (Qwen3.8-27B): <b>${botMsg.llm_ms} мс</b>
  `;
  document.getElementById('sourcesBox').innerHTML = (botMsg.sources || []).map(s => `
    <div style="margin-bottom:8px;border-bottom:1px solid #eee;padding-bottom:6px;">
      <div style="font-weight:600;color:#1D2023;">${s.header}</div>
      <div style="color:#626C77;font-size:11.5px;">${s.excerpt}</div>
    </div>
  `).join('') || '—';
}

async function sendMsg() {
  const input = document.getElementById('msgInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  const box = document.getElementById('chatBox');
  box.innerHTML += `<div class="msg user">${text}</div>`;
  box.scrollTop = box.scrollHeight;

  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({session_id: currentSessionId, message: text})
  });
  const data = await res.json();
  currentSessionId = data.session_id;
  await selectSession(currentSessionId);
}

startNewSession();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page():
    return INDEX_HTML
