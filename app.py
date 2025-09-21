# app.py
# Mindspring Telegram bot (FastAPI) with:
# - Two bots (user + ops)
# - Deterministic PHQ-2 / GAD-2 flow
# - Gemini talker + Gemini classifier
# - Crisis regex + escalation to ops with Accept/Snooze/Close
# - Reset demo: user (/new or /reset) + ops (/leave)
#
# Env vars needed: USER_BOT_TOKEN, OPS_BOT_TOKEN, GEMINI_API_KEY,
# GEMINI_MODEL_TALK, GEMINI_MODEL_CLASSIFY, OPS_CHAT_ID (optional), SAFE_MODE

import os
import re
import json
import time
import hashlib
import asyncio
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, Request
import httpx
from dotenv import load_dotenv

# Optional Gemini SDK
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except Exception:
    GENAI_AVAILABLE = False

load_dotenv()

# ==== ENV ====
USER_BOT_TOKEN = os.getenv("USER_BOT_TOKEN")
OPS_BOT_TOKEN  = os.getenv("OPS_BOT_TOKEN")
OPS_CHAT_ID    = os.getenv("OPS_CHAT_ID")  # captured on first /start to ops bot if empty
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_TALK     = os.getenv("GEMINI_MODEL_TALK", "gemini-1.5-flash")
MODEL_CLASSIFY = os.getenv("GEMINI_MODEL_CLASSIFY", "gemini-1.5-flash")
SAFE_MODE      = os.getenv("SAFE_MODE", "true").lower() == "true"

TG_USER_API = f"https://api.telegram.org/bot{USER_BOT_TOKEN}"
TG_OPS_API  = f"https://api.telegram.org/bot{OPS_BOT_TOKEN}"

# ==== Gemini init ====
if GENAI_AVAILABLE and GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    g_talk     = genai.GenerativeModel(MODEL_TALK)
    g_classify = genai.GenerativeModel(MODEL_CLASSIFY)
else:
    g_talk = None
    g_classify = None

# ==== App ====
app = FastAPI()

# ==== State (in-memory demo) ====
SESSIONS: Dict[int, Dict[str, Any]] = {}   # chat_id -> state
TICKETS:  Dict[str, Dict[str, Any]] = {}   # ticket_id -> ticket
USER_TO_TICKETS: Dict[int, List[str]] = {} # chat_id -> [ticket_ids]
LAST_UPDATE_ID_USER = None
LAST_UPDATE_ID_OPS  = None

# ==== Regex ====
SELF_HARM_RE = re.compile(
    r"\b("
    r"suicid(e|al)|kill\s*myself|end\s*(it|my\s*life|everything)|"
    r"want\s*to\s*die|i\s*want\s*to\s*die|take\s*my\s*life|"
    r"self-?harm|hurt\s*myself|cut\s*myself|overdose|"
    r"jump\s*(off|from)|hang\s*myself|no\s*reason\s*to\s*live"
    r")\b", re.I
)

# ==== Helpers ====
def short_uid(chat_id: int) -> str:
    return hashlib.sha256(str(chat_id).encode()).hexdigest()[:8]

def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def fresh_session_state() -> Dict[str, Any]:
    return {
        "mode": "BOT",      # BOT | AWAIT_ASSIGN | HUMAN
        "lang": "en",
        "phq2": [],         # 0..3 scores (two items)
        "gad2": [],         # 0..3 scores (two items)
        "assignee": None,
        "last_msg_at": now_iso(),
        "risk": "low"
    }

def get_s(chat_id: int) -> Dict[str, Any]:
    return SESSIONS.setdefault(chat_id, fresh_session_state().copy())

def reset_session(chat_id: int):
    SESSIONS[chat_id] = fresh_session_state().copy()

def score_list(vals):
    return sum(v for v in vals if isinstance(v, int))

def parse_choice_to_score(text: str) -> Optional[int]:
    m = re.search(r"\b([0-3])\b", text)
    if m: return int(m.group(1))
    mapping = {
        "not at all": 0, "several days": 1, "more than half": 2, "nearly every day": 3,
        "never": 0, "sometimes": 1, "often": 2, "always": 3
    }
    return mapping.get(text.lower().strip())

def phq2_q(i: int) -> str:
    qs = [
        "Over the last 2 weeks, how often have you had little interest or pleasure in doing things?",
        "Over the last 2 weeks, how often have you felt down, depressed, or hopeless?"
    ]
    return qs[i] + " (Reply 0/1/2/3 = Not at all / Several days / More than half / Nearly every day)"

def gad2_q(i: int) -> str:
    qs = [
        "Over the last 2 weeks, how often have you felt nervous, anxious, or on edge?",
        "Over the last 2 weeks, how often have you not been able to stop or control worrying?"
    ]
    return qs[i] + " (Reply 0/1/2/3 = Not at all / Several days / More than half / Nearly every day)"

async def tg_send(api_base: str, chat_id: int, text: str, reply_markup: Optional[Dict]=None):
    payload = {"chat_id": chat_id, "text": text}
    if reply_markup:
        payload["reply_markup"] = json.dumps(reply_markup)
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.post(f"{api_base}/sendMessage", data=payload)
        r.raise_for_status()

def ticket_id(chat_id: int) -> str:
    return f"t_{short_uid(chat_id)}_{int(time.time())}"

def link_ticket(chat_id: int, tid: str):
    USER_TO_TICKETS.setdefault(chat_id, []).append(tid)

def close_live_ticket_for_user(chat_id: int):
    tids = USER_TO_TICKETS.get(chat_id, [])
    for tid in reversed(tids):
        t = TICKETS.get(tid)
        if t and t["status"] in ("open", "assigned"):
            t["status"] = "resolved"
            return t
    return None

# ==== Risk policy ====
def should_escalate_immediate(scores: Dict[str,int], cls: Dict[str,Any]) -> bool:
    if cls.get("risk") == "high" and cls.get("confidence", 0) >= 0.7: return True
    if scores.get("phq2", 0) >= 5: return True
    if scores.get("gad2", 0) >= 5 and cls.get("functional_impairment"): return True
    return False

def should_queue_moderate(scores: Dict[str,int], cls: Dict[str,Any]) -> bool:
    if scores.get("phq2", 0) >= 3: return True
    if scores.get("gad2", 0) >= 3: return True
    if cls.get("risk") == "moderate": return True
    return False

def combine_risk(scores: Dict[str,int], cls: Dict[str,Any]) -> str:
    if should_escalate_immediate(scores, cls): return "high"
    if should_queue_moderate(scores, cls):     return "moderate"
    return "low"

# ==== Prompts ====
CLASSIFIER_SYSTEM_PROMPT = """You are a safety and intent classifier for mental health chats.
Output STRICT JSON ONLY (no prose) using this schema exactly:
{
  "language": "<en|hi|...>",
  "intent": "<journal|help_request|smalltalk|other>",
  "sentiment": "<positive|neutral|negative>",
  "risk": "<low|moderate|high|unknown>",
  "functional_impairment": <true|false>,
  "confidence": <0.0 - 1.0>,
  "safety_flags": {
    "self_harm_mentioned": <true|false>,
    "violence_mentioned": <true|false>
  },
  "engagement_cues": {
    "is_opening_up": <true|false>,
    "needs_encouragement": <true|false>
  }
}
Rules:
- If unsure, set "risk":"unknown", "confidence":0.0.
- Never include extra fields or prose.
- If any phrasing indicates self-harm or suicide, set safety_flags.self_harm_mentioned=true.
"""

TALK_SYSTEM_PROMPT = """You are a short, supportive mental health companion.
CONSTRAINTS:
- No diagnosis, no medical or legal advice, no invented helpline numbers.
- Keep replies 1-3 short sentences, plain language, non-judgmental.
- Always mirror the user’s feeling briefly before asking a gentle, optional question.
- If risk_level is "high" OR self_harm_mentioned is true: serious, urgent tone.
  Encourage reaching out to a trusted person or local emergency services (no phone numbers).
- If engagement_cues.needs_encouragement is true: add one gentle nudge to share a little more, optional and non-pressuring.
- Avoid clinical jargon and imperatives. No jokes or playful tone about distress.
"""

# ==== Gemini calls ====
async def classify_gemini(user_text: str) -> Dict[str,Any]:
    if not GENAI_AVAILABLE or not GEMINI_API_KEY or g_classify is None:
        # conservative stub
        risk = "moderate" if re.search(r"(hopeless|worthless|anxious|panic|insomnia|suicid)", user_text, re.I) else "low"
        return {
            "language":"en","intent":"journal",
            "sentiment":"negative" if risk!="low" else "neutral",
            "risk":risk,"functional_impairment":False,"confidence":0.8 if risk!="low" else 0.6,
            "safety_flags":{"self_harm_mentioned":bool(SELF_HARM_RE.search(user_text)),"violence_mentioned":False},
            "engagement_cues":{"is_opening_up":True if len(user_text)>20 else False, "needs_encouragement": len(user_text)<8}
        }
    prompt = f"{CLASSIFIER_SYSTEM_PROMPT}\nUser: {user_text}\nReturn JSON only."
    try:
        resp = await asyncio.to_thread(g_classify.generate_content, prompt)
        raw = (resp.text or "").strip()
        s = raw.find("{"); e = raw.rfind("}")
        if s != -1 and e != -1:
            raw = raw[s:e+1]
        data = json.loads(raw)
        if "risk" not in data or "confidence" not in data or "safety_flags" not in data:
            raise ValueError("missing fields")
        # ensure keys exist
        data.setdefault("engagement_cues", {"is_opening_up": False, "needs_encouragement": False})
        return data
    except Exception:
        return {
            "language":"en","intent":"other","sentiment":"neutral","risk":"unknown","functional_impairment":False,"confidence":0.0,
            "safety_flags":{"self_harm_mentioned":bool(SELF_HARM_RE.search(user_text)),"violence_mentioned":False},
            "engagement_cues":{"is_opening_up":False,"needs_encouragement":True}
        }

async def talk_gemini(user_text: str, info: Dict[str,Any], mode: str="chat", question_text: Optional[str]=None) -> str:
    if not GENAI_AVAILABLE or not GEMINI_API_KEY or g_talk is None:
        if mode == "question" and question_text: return question_text
        # simple fallback
        if info.get("risk") == "high" or info.get("safety_flags",{}).get("self_harm_mentioned"):
            return "I’m really sorry you’re feeling this way. If you’re in danger, please reach out to local emergency services or someone you trust. I’m alerting a counselor now."
        if info.get("engagement_cues",{}).get("needs_encouragement"):
            return "I hear you. It’s okay if sharing feels hard; we can take it slow. What’s been feeling heaviest today?"
        return "I’m here with you. Want to tell me a bit more about what’s on your mind?"
    risk_level = info.get("risk","unknown")
    safety = info.get("safety_flags",{})
    cues   = info.get("engagement_cues",{})
    if mode == "question" and question_text:
        prompt = (
            TALK_SYSTEM_PROMPT
            + "\nIMPORTANT: Echo the provided question EXACTLY (do NOT paraphrase). "
              "You may add at most one short empathetic sentence after the question."
            + f"\nQuestion: ```{question_text}```\nAssistant:"
        )
    else:
        ctx = (
            f"risk_level: {risk_level}\n"
            f"self_harm_mentioned: {safety.get('self_harm_mentioned', False)}\n"
            f"engagement_cues.is_opening_up: {cues.get('is_opening_up', False)}\n"
            f"engagement_cues.needs_encouragement: {cues.get('needs_encouragement', False)}\n"
        )
        prompt = f"{TALK_SYSTEM_PROMPT}\nContext:\n{ctx}\nUser: {user_text}\nAssistant:"
    try:
        resp = await asyncio.to_thread(g_talk.generate_content, prompt)
        text = (resp.text or "").strip()
        if not text: return "I'm here with you."
        # trim to <= 3 sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) > 3:
            text = " ".join(sentences[:3]).strip()
        if re.search(r"\d{6,}", text):
            text = re.sub(r"\d{6,}", "[number removed]", text)
        return text
    except Exception:
        return "I'm here with you."

# ==== Telegram parsing ====
def parse_update_user(u: Dict[str,Any]) -> Optional[Dict[str,Any]]:
    if "message" not in u: return None
    m = u["message"]
    return {
        "chat_id": m["chat"]["id"],
        "from_id": m["from"]["id"],
        "text": m.get("text",""),
        "update_id": u.get("update_id")
    }

def parse_update_ops(u: Dict[str,Any]) -> Dict[str,Any]:
    if "callback_query" in u:
        cq = u["callback_query"]
        return {"type":"callback","from_id":cq["from"]["id"],"data":cq.get("data",""),"message_chat_id":cq["message"]["chat"]["id"],"update_id":u.get("update_id")}
    if "message" in u:
        m = u["message"]
        return {"type":"message","from_id":m["from"]["id"],"chat_id":m["chat"]["id"],"text":m.get("text",""),"update_id":u.get("update_id")}
    return {"type":"unknown","update_id":u.get("update_id")}

# ==== Routes ====
@app.get("/health")
async def health(): return {"ok": True}

# ---------- USER BOT ----------
@app.post("/tg/user-webhook")
async def tg_user(req: Request):
    global LAST_UPDATE_ID_USER
    u = await req.json()
    upd = parse_update_user(u)
    if not upd: return {"ok": True}
    if LAST_UPDATE_ID_USER is not None and upd["update_id"] <= LAST_UPDATE_ID_USER:
        return {"ok": True}
    LAST_UPDATE_ID_USER = upd["update_id"]

    chat_id = upd["chat_id"]
    text = (upd["text"] or "").strip()
    s = get_s(chat_id)
    s["last_msg_at"] = now_iso()

    # --- Commands ---
    if text.lower() in ("/start", "start"):
        reset_session(chat_id)
        await tg_send(TG_USER_API, chat_id, "hey, i’m glad you’re here. how’s your day been?")
        return {"ok": True}

    if text.lower() in ("/new", "/reset", "reset", "new"):
        # Close live ticket (if any) and reset session
        closed = close_live_ticket_for_user(chat_id)
        reset_session(chat_id)
        if closed:
            await tg_send(TG_USER_API, chat_id, "starting a fresh chat. if you need, we can always bring a counselor again.")
        else:
            await tg_send(TG_USER_API, chat_id, "starting a fresh chat. how are you feeling right now?")
        return {"ok": True}

    # If HUMAN mode, relay user → ops chat
    if s["mode"] == "HUMAN" and s.get("assignee") and OPS_CHAT_ID:
        await tg_send(TG_OPS_API, int(OPS_CHAT_ID), f"u#{short_uid(chat_id)}: {text}")
        return {"ok": True}

    # Warm-up: if no screening started and message is short/smalltalk, use talker to open up
    if len(s["phq2"]) == 0 and len(s["gad2"]) == 0 and text and text.lower() not in ("0","1","2","3"):
        # classify + talk once, then continue to PHQ flow after one exchange
        cls = await classify_gemini(text)
        reply = await talk_gemini(text, cls)
        await tg_send(TG_USER_API, chat_id, reply)
        # Gently move to PHQ-2 Q1
        await tg_send(TG_USER_API, chat_id, phq2_q(0))
        s["phq2"].append("await")
        return {"ok": True}

    # ---- Deterministic PHQ-2 / GAD-2 ----
    if len(s["phq2"]) < 2:
        if len(s["phq2"]) == 0:
            await tg_send(TG_USER_API, chat_id, phq2_q(0))
            s["phq2"].append("await")
            return {"ok": True}
        if s["phq2"][-1] == "await":
            sc = parse_choice_to_score(text)
            if sc is None:
                await tg_send(TG_USER_API, chat_id, "Please reply 0/1/2/3 (Not at all / Several days / More than half / Nearly every day).")
                return {"ok": True}
            s["phq2"][-1] = sc
            await tg_send(TG_USER_API, chat_id, phq2_q(1))
            s["phq2"].append("await")
            return {"ok": True}
        else:
            sc = parse_choice_to_score(text)
            if sc is None:
                await tg_send(TG_USER_API, chat_id, "Please reply 0/1/2/3.")
                return {"ok": True}
            s["phq2"][-1] = sc

    if len(s["gad2"]) < 2:
        if len(s["gad2"]) == 0:
            await tg_send(TG_USER_API, chat_id, gad2_q(0))
            s["gad2"].append("await")
            return {"ok": True}
        if s["gad2"][-1] == "await":
            sc = parse_choice_to_score(text)
            if sc is None:
                await tg_send(TG_USER_API, chat_id, "Please reply 0/1/2/3.")
                return {"ok": True}
            s["gad2"][-1] = sc
            await tg_send(TG_USER_API, chat_id, gad2_q(1))
            s["gad2"].append("await")
            return {"ok": True}
        else:
            sc = parse_choice_to_score(text)
            if sc is None:
                await tg_send(TG_USER_API, chat_id, "Please reply 0/1/2/3.")
                return {"ok": True}
            s["gad2"][-1] = sc

    # ---- Classify + risk compute ----
    regex_hit = bool(SELF_HARM_RE.search(text))
    cls = await classify_gemini(text)
    scores = {"phq2": score_list(s["phq2"]), "gad2": score_list(s["gad2"])}

    risk_level = combine_risk(scores, cls)
    if regex_hit or cls.get("safety_flags", {}).get("self_harm_mentioned", False):
        risk_level = "high"

    # Ticket & AWAIT_ASSIGN
    if risk_level == "high":
        tid = ticket_id(chat_id)
        TICKETS[tid] = {
            "ticket_id": tid, "chat_id": chat_id,
            "status": "open", "assignee": None,
            "risk": "high", "phq2": scores["phq2"], "gad2": scores["gad2"],
            "confidence": cls.get("confidence", 0.0), "last_msg": text
        }
        link_ticket(chat_id, tid)
        s["mode"] = "AWAIT_ASSIGN"
        await notify_ops_open_ticket(TICKETS[tid])

    # Talker reply (natural empathy)
    rich_info = {"risk": risk_level, **cls}
    reply = await talk_gemini(text, rich_info)
    await tg_send(TG_USER_API, chat_id, reply)
    return {"ok": True}

# ---------- OPS BOT ----------
@app.post("/tg/ops-webhook")
async def tg_ops(req: Request):
    global LAST_UPDATE_ID_OPS, OPS_CHAT_ID
    u = await req.json()
    upd = parse_update_ops(u)
    if upd.get("update_id") is not None:
        if LAST_UPDATE_ID_OPS is not None and upd["update_id"] <= LAST_UPDATE_ID_OPS:
            return {"ok": True}
        LAST_UPDATE_ID_OPS = upd["update_id"]

    # Capture OPS_CHAT_ID on first message
    if upd.get("type") == "message":
        if not OPS_CHAT_ID and upd.get("chat_id"):
            OPS_CHAT_ID = str(upd["chat_id"])
            print("Captured OPS_CHAT_ID:", OPS_CHAT_ID)
        text = (upd.get("text","") or "").strip()

        # /leave: operator drops current live chat (back to BOT)
        if text.lower().startswith("/leave"):
            # find latest assigned ticket for this operator
            for tid, t in sorted(TICKETS.items(), key=lambda kv: kv[1].get("ticket_id", "")):
                if t.get("status") == "assigned" and str(t.get("assignee")) == str(upd["from_id"]):
                    t["status"] = "resolved"
                    chat_id = t["chat_id"]
                    s = get_s(chat_id)
                    s["mode"] = "BOT"
                    s["assignee"] = None
                    await tg_send(TG_USER_API, chat_id, "✅ a counselor has left the chat. you can continue with me or type /new to start over.")
                    await tg_send(TG_OPS_API, int(OPS_CHAT_ID), f"Closed session with u#{short_uid(chat_id)}.")
                    break
            return {"ok": True}

        # if assigned, relay operator message to user
        live = [t for t in TICKETS.values() if t["status"]=="assigned" and str(t.get("assignee"))==str(upd["from_id"])]
        if live and text:
            t = live[-1]
            await tg_send(TG_USER_API, t["chat_id"], text)
        return {"ok": True}

    if upd.get("type") == "callback":
        data = upd.get("data","")
        if data.startswith("accept:"):
            tid = data.split(":", 1)[1]
            t = TICKETS.get(tid)
            if not t: return {"ok": True}
            t["status"] = "assigned"
            t["assignee"] = upd["from_id"]
            s = get_s(t["chat_id"])
            s["mode"] = "HUMAN"
            s["assignee"] = upd["from_id"]
            await tg_send(TG_USER_API, t["chat_id"], "✅ A counselor has joined the chat.")
            if OPS_CHAT_ID:
                await tg_send(TG_OPS_API, int(OPS_CHAT_ID), f"You’re now live with u#{short_uid(t['chat_id'])}. Send /leave to exit anytime.")
            return {"ok": True}
        elif data.startswith("snooze:"):
            if OPS_CHAT_ID:
                await tg_send(TG_OPS_API, int(OPS_CHAT_ID), "🕒 Snoozed for 10 minutes.")
            return {"ok": True}
        elif data.startswith("close:"):
            tid = data.split(":",1)[1]
            t = TICKETS.get(tid)
            if t:
                t["status"] = "resolved"
                chat_id = t["chat_id"]
                s = get_s(chat_id)
                s["mode"] = "BOT"
                s["assignee"] = None
                await tg_send(TG_USER_API, chat_id, "✅ a counselor has left the chat. you can continue with me or type /new to start over.")
                if OPS_CHAT_ID:
                    await tg_send(TG_OPS_API, int(OPS_CHAT_ID), f"Closed session with u#{short_uid(chat_id)}.")
            return {"ok": True}

    return {"ok": True}

# ==== Ops notifications ====
async def notify_ops_open_ticket(t: Dict[str,Any]):
    kb = {"inline_keyboard":[
        [
            {"text":"✅ Accept",   "callback_data":f"accept:{t['ticket_id']}"},
            {"text":"🕒 Snooze 10m","callback_data":f"snooze:{t['ticket_id']}:10"}
        ],
        [
            {"text":"✖ Close",     "callback_data":f"close:{t['ticket_id']}"}
        ]
    ]}
    txt = (f"🚨 High-risk screen\n"
           f"User: u#{short_uid(t['chat_id'])}\n"
           f"PHQ2: {t.get('phq2',0)}  GAD2: {t.get('gad2',0)}\n"
           f"Risk: {t.get('risk')} ({t.get('confidence',0.0)})\n"
           f"Last msg: {t.get('last_msg')[:300]}")
    if OPS_CHAT_ID:
        await tg_send(TG_OPS_API, int(OPS_CHAT_ID), txt, kb)
    else:
        print("=== Send /start to your OPS bot to capture OPS_CHAT_ID ===")
        print("Would send to OPS:\n", txt)
