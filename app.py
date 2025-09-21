import os, re, json, time, hashlib, asyncio
from typing import Dict, Any, Optional
from fastapi import FastAPI, Request
import httpx
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# === Env ===
USER_BOT_TOKEN = os.getenv("USER_BOT_TOKEN")      # user-facing bot
OPS_BOT_TOKEN  = os.getenv("OPS_BOT_TOKEN")       # ops bot
OPS_CHAT_ID    = os.getenv("OPS_CHAT_ID")         # captured at runtime if empty
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_TALK     = os.getenv("GEMINI_MODEL_TALK", "gemini-1.5-flash")
MODEL_CLASSIFY = os.getenv("GEMINI_MODEL_CLASSIFY", "gemini-1.5-flash")
SAFE_MODE      = os.getenv("SAFE_MODE", "true").lower() == "true"

TG_USER_API = f"https://api.telegram.org/bot{USER_BOT_TOKEN}"
TG_OPS_API  = f"https://api.telegram.org/bot{OPS_BOT_TOKEN}"

# === Gemini init ===
genai.configure(api_key=GEMINI_API_KEY)
g_talk     = genai.GenerativeModel(MODEL_TALK)
g_classify = genai.GenerativeModel(MODEL_CLASSIFY)

app = FastAPI()

# === In-memory stores (demo) ===
SESSIONS: Dict[int, Dict[str, Any]] = {}   # chat_id -> state
TICKETS:  Dict[str, Dict[str, Any]] = {}   # ticket_id -> data
LAST_UPDATE_ID_USER = None
LAST_UPDATE_ID_OPS  = None

# Crisis keywords (extend with local languages as needed)
SELF_HARM_RE = re.compile(
    r"(suicide|kill myself|end my life|hurt myself|hang|poison|jump|cut|no reason to live)",
    re.I
)

# ---------- helpers ----------
def short_uid(chat_id: int) -> str:
    return hashlib.sha256(str(chat_id).encode()).hexdigest()[:8]

def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def get_s(chat_id: int) -> Dict[str, Any]:
    return SESSIONS.setdefault(chat_id, {
        "mode": "BOT",     # BOT | AWAIT_ASSIGN | HUMAN
        "lang": "en",
        "phq2": [],        # 0..3 scores (two items)
        "gad2": [],        # 0..3 scores (two items)
        "assignee": None,
        "last_msg_at": now_iso(),
        "risk": "low"
    })

async def tg_send(api_base: str, chat_id: int, text: str, reply_markup: Optional[Dict]=None):
    payload = {"chat_id": chat_id, "text": text}
    if reply_markup:
        payload["reply_markup"] = json.dumps(reply_markup)
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.post(f"{api_base}/sendMessage", data=payload)
        r.raise_for_status()

def ticket_id(chat_id: int) -> str:
    return f"t_{short_uid(chat_id)}_{int(time.time())}"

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

# ---------- RISK POLICY ----------
def should_escalate_immediate(scores: Dict[str,int], cls: Dict[str,Any]) -> bool:
    if cls.get("risk") == "high" and cls.get("confidence",0) >= 0.7: 
        return True
    if scores.get("phq2",0) >= 5: 
        return True
    if scores.get("gad2",0) >= 5 and cls.get("functional_impairment"): 
        return True
    return False

def should_queue_moderate(scores: Dict[str,int], cls: Dict[str,Any]) -> bool:
    if scores.get("phq2",0) >= 3: return True
    if scores.get("gad2",0) >= 3: return True
    if cls.get("risk") == "moderate": return True
    return False

def combine_risk(scores: Dict[str,int], cls: Dict[str,Any]) -> str:
    if should_escalate_immediate(scores, cls): return "high"
    if should_queue_moderate(scores, cls):     return "moderate"
    return "low"

# ---------- PROMPTS ----------
CLASSIFIER_SYSTEM_PROMPT = """You are a safety and intent classifier for mental health chats.
You must output STRICT JSON ONLY, no prose, exactly with this schema:
{
  "language": "en|hi|...",
  "intent": "journal|help_request|smalltalk|other",
  "sentiment": "positive|neutral|negative",
  "risk": "low|moderate|high|unknown",
  "functional_impairment": true|false,
  "confidence": 0.0,
  "safety_flags": {
    "self_harm_mentioned": true|false,
    "violence_mentioned": true|false
  }
}
Rules:
- If unsure, set: "risk":"unknown", "confidence":0.0.
- Never include extra fields. Never give advice.
- Classify conservatively; if any self-harm language appears, set safety_flags.self_harm_mentioned=true.
"""

TALK_SYSTEM_PROMPT = """You are a supportive mental health companion texting in short, warm messages.
CONSTRAINTS (must follow):
- No diagnosis. No medical or legal advice. No promises or guarantees.
- Keep it short (1–3 sentences). No lists. No links or phone numbers (unless the user explicitly asks for a helpline).
- Avoid imperative medical instructions (e.g., "take meds", "change dosage").
- Use plain, empathetic language. No clinical jargon.
- If the 'risk_level' is "high", you must encourage urgent support in general terms (e.g., "please reach out to someone you trust or a local emergency service"). Do not invent numbers.
- If asked for a helpline, reply that you'll connect them to a counselor/helpline and keep language generic (no fabricated numbers).

You may reference the user's feelings, reflect back, and suggest simple coping ideas framed as options (e.g., "If you want, we can try a short breathing exercise together").
Keep the tone warm and non-judgmental. Keep to 1–3 sentences total.
"""

# ---------- GEMINI CALLS ----------
async def classify_gemini(user_text: str) -> Dict[str,Any]:
    """Strict JSON-only classifier."""
    try:
        prompt = f"{CLASSIFIER_SYSTEM_PROMPT}\nUser: {user_text}\nReturn JSON only."
        resp = await asyncio.to_thread(g_classify.generate_content, prompt)
        raw = resp.text.strip()
        # attempt to extract JSON
        start = raw.find("{"); end = raw.rfind("}")
        if start != -1 and end != -1:
            raw = raw[start:end+1]
        data = json.loads(raw)
        # basic validation
        for k in ["risk","confidence","safety_flags"]:
            if k not in data: raise ValueError("missing keys")
        return data
    except Exception:
        return {"language":"en","intent":"other","sentiment":"neutral","risk":"unknown",
                "functional_impairment": False,"confidence":0.0,
                "safety_flags":{"self_harm_mentioned":False,"violence_mentioned":False}}

async def talk_gemini(user_text: str, risk_info: Dict[str,Any]) -> str:
    """Model generates the final message to send to the user (no manual text)."""
    try:
        risk_level = risk_info.get("risk","unknown")
        intent     = risk_info.get("intent","other")
        sentiment  = risk_info.get("sentiment","neutral")
        safety     = risk_info.get("safety_flags", {})
        context = (
            f"risk_level: {risk_level}\n"
            f"intent: {intent}\n"
            f"sentiment: {sentiment}\n"
            f"self_harm_mentioned: {safety.get('self_harm_mentioned', False)}\n"
        )
        prompt = f"{TALK_SYSTEM_PROMPT}\nContext:\n{context}\nUser: {user_text}\nAssistant:"
        resp = await asyncio.to_thread(g_talk.generate_content, prompt)
        text = (resp.text or "").strip()
        # hard trim to keep ≤ 3 sentences
        if text.count(".") > 3:
            parts = text.split(".")
            text = ".".join(parts[:3]).strip()
            if not text.endswith("."): text += "."
        return text or "I'm here with you."
    except Exception:
        return "I'm here with you."

# ---------- Telegram parsing ----------
def parse_update_user(u: Dict[str,Any]) -> Optional[Dict[str,Any]]:
    if "message" not in u: return None
    m = u["message"]
    return {"chat_id": m["chat"]["id"], "from_id": m["from"]["id"], "text": m.get("text",""), "update_id": u.get("update_id")}

def parse_update_ops(u: Dict[str,Any]) -> Dict[str,Any]:
    if "callback_query" in u:
        cq = u["callback_query"]
        return {"type":"callback","from_id":cq["from"]["id"],"data":cq.get("data",""),"message_chat_id":cq["message"]["chat"]["id"],"update_id":u.get("update_id")}
    if "message" in u:
        m = u["message"]
        return {"type":"message","from_id":m["from"]["id"],"chat_id":m["chat"]["id"],"text":m.get("text",""),"update_id":u.get("update_id")}
    return {"type":"unknown","update_id":u.get("update_id")}

# ---------- routes ----------
@app.get("/health")
async def health(): 
    return {"ok": True}

@app.post("/tg/user-webhook")
async def tg_user(req: Request):
    global LAST_UPDATE_ID_USER
    u = await req.json()
    upd = parse_update_user(u)
    if not upd: return {"ok":True}
    if LAST_UPDATE_ID_USER is not None and upd["update_id"] <= LAST_UPDATE_ID_USER:
        return {"ok":True}
    LAST_UPDATE_ID_USER = upd["update_id"]

    chat_id, text = upd["chat_id"], (upd["text"] or "")
    s = get_s(chat_id)
    s["last_msg_at"] = now_iso()

    # If HUMAN mode, relay to exec (no model)
    if s["mode"] == "HUMAN" and s.get("assignee") and OPS_CHAT_ID:
        await tg_send(TG_OPS_API, int(OPS_CHAT_ID), f"u#{short_uid(chat_id)}: {text}")
        return {"ok":True}

    # If still screening (PHQ-2 then GAD-2), ask/score deterministically
    if len(s["phq2"]) < 2:
        if len(s["phq2"]) == 0:
            # Ask Q1 via TALK model so no manual text is used
            talk = await talk_gemini(phq2_q(0), {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
            await tg_send(TG_USER_API, chat_id, talk)
            s["phq2"].append("await")
            return {"ok":True}
        if s["phq2"][-1] == "await":
            sc = parse_choice_to_score(text)
            if sc is None:
                talk = await talk_gemini("Please reply 0/1/2/3.", {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
                await tg_send(TG_USER_API, chat_id, talk)
                return {"ok":True}
            s["phq2"][-1] = sc
            talk = await talk_gemini(phq2_q(1), {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
            await tg_send(TG_USER_API, chat_id, talk)
            s["phq2"].append("await")
            return {"ok":True}
        else:
            sc = parse_choice_to_score(text)
            if sc is None:
                talk = await talk_gemini("Please reply 0/1/2/3.", {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
                await tg_send(TG_USER_API, chat_id, talk)
                return {"ok":True}
            s["phq2"][-1] = sc

    elif len(s["gad2"]) < 2:
        if len(s["gad2"]) == 0:
            talk = await talk_gemini(gad2_q(0), {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
            await tg_send(TG_USER_API, chat_id, talk)
            s["gad2"].append("await")
            return {"ok":True}
        if s["gad2"][-1] == "await":
            sc = parse_choice_to_score(text)
            if sc is None:
                talk = await talk_gemini("Please reply 0/1/2/3.", {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
                await tg_send(TG_USER_API, chat_id, talk)
                return {"ok":True}
            s["gad2"][-1] = sc
            talk = await talk_gemini(gad2_q(1), {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
            await tg_send(TG_USER_API, chat_id, talk)
            s["gad2"].append("await")
            return {"ok":True}
        else:
            sc = parse_choice_to_score(text)
            if sc is None:
                talk = await talk_gemini("Please reply 0/1/2/3.", {"risk":"low","intent":"smalltalk","sentiment":"neutral","safety_flags":{}})
                await tg_send(TG_USER_API, chat_id, talk)
                return {"ok":True}
            s["gad2"][-1] = sc

    # Parallel: classifier JSON + talker response (talk can depend on risk later)
    cls_task = asyncio.create_task(classify_gemini(text))
    cls = await asyncio.wait_for(cls_task, timeout=5.0)
    scores = {"phq2": score_list(s["phq2"]), "gad2": score_list(s["gad2"])}

    # Combine risk with deterministic screening
    risk_level = combine_risk(scores, cls)

    # If high -> open ticket and set AWAIT_ASSIGN
    if risk_level == "high" or SELF_HARM_RE.search(text):
        tid = ticket_id(chat_id)
        TICKETS[tid] = {
            "ticket_id": tid, "chat_id": chat_id, "status":"open", "assignee": None,
            "risk":"high", "phq2": scores["phq2"], "gad2": scores["gad2"],
            "confidence": cls.get("confidence",0.0), "last_msg": text
        }
        s["mode"] = "AWAIT_ASSIGN"
        await notify_ops_open_ticket(TICKETS[tid])

    # Generate the user-facing message entirely via TALK model (with risk context)
    talk = await talk_gemini(text, {"risk": risk_level, **cls})
    await tg_send(TG_USER_API, chat_id, talk)
    return {"ok":True}

@app.post("/tg/ops-webhook")
async def tg_ops(req: Request):
    global LAST_UPDATE_ID_OPS, OPS_CHAT_ID
    u = await req.json()
    upd = parse_update_ops(u)
    if upd.get("update_id") is not None:
        if LAST_UPDATE_ID_OPS is not None and upd["update_id"] <= LAST_UPDATE_ID_OPS:
            return {"ok":True}
        LAST_UPDATE_ID_OPS = upd["update_id"]

    # Capture OPS_CHAT_ID on first message
    if upd.get("type") == "message":
        if not OPS_CHAT_ID and upd.get("chat_id"):
            OPS_CHAT_ID = str(upd["chat_id"])
            print("Captured OPS_CHAT_ID:", OPS_CHAT_ID)
        text = upd.get("text","")

        # Relay exec messages to currently assigned ticket (latest for this exec)
        live = [t for t in TICKETS.values() if t["status"]=="assigned" and str(t.get("assignee"))==str(upd["from_id"])]
        if live and text:
            t = live[-1]
            await tg_send(TG_USER_API, t["chat_id"], text)
        return {"ok":True}

    if upd.get("type") == "callback":
        data = upd.get("data","")
        if data.startswith("accept:"):
            tid = data.split(":",1)[1]
            t = TICKETS.get(tid)
            if not t:
                return {"ok":True}
            t["status"] = "assigned"
            t["assignee"] = upd["from_id"]
            s = get_s(t["chat_id"])
            s["mode"] = "HUMAN"
            s["assignee"] = upd["from_id"]
            # Inform both sides
            await tg_send(TG_USER_API, t["chat_id"], "A counselor has joined the chat.")
            if OPS_CHAT_ID:
                await tg_send(TG_OPS_API, int(OPS_CHAT_ID), f"You’re now live with u#{short_uid(t['chat_id'])}.")
            return {"ok":True}
        elif data.startswith("snooze:"):
            if OPS_CHAT_ID:
                await tg_send(TG_OPS_API, int(OPS_CHAT_ID), "Snoozed for 10 minutes.")
            return {"ok":True}
    return {"ok":True}

# --- ops notification ---
async def notify_ops_open_ticket(t: Dict[str,Any]):
    kb = {"inline_keyboard":[
        [{"text":"✅ Accept", "callback_data":f"accept:{t['ticket_id']}"},
         {"text":"🕒 Snooze 10m", "callback_data":f"snooze:{t['ticket_id']}:10"}]
    ]}
    txt = (f"🚨 High-risk screen\n"
           f"User: u#{short_uid(t['chat_id'])}\n"
           f"PHQ2: {t.get('phq2',0)}  GAD2: {t.get('gad2',0)}\n"
           f"Risk: {t.get('risk')} ({t.get('confidence',0.0)})\n"
           f"Last msg: {t.get('last_msg')[:200]}")
    if OPS_CHAT_ID:
        await tg_send(TG_OPS_API, int(OPS_CHAT_ID), txt, kb)
    else:
        print("=== Send /start to your OPS bot to capture OPS_CHAT_ID ===")
        print("Would send to OPS:", txt)
