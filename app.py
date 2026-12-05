"""Vaani Verify - web interface (runs on your own PC, fully offline).

Run:   python app.py
Open:  http://localhost:5000
Needs: pip install flask   (one time)
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"          # must be set before the model libraries load
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import csv
import random
import smtplib
import ssl
import threading
from datetime import datetime
from email.message import EmailMessage

from flask import Flask, Response, jsonify, render_template_string, request

import live_attendance as la

ROSTER_FILE = "roster.csv"
SUBJECTS_FILE = "subjects.txt"
MAIL_LOG = "mail_log.csv"          # date, subject, student_id, name, email, status, time

app = Flask(__name__)
lock = threading.Lock()
stop_event = threading.Event()
worker = None
database = {}

state = {
    "running": False,
    "phase": "idle",          # idle | waiting | speak | checking
    "code": "",
    "kind": "info",           # info | ok | bad
    "message": "Press Start to begin.",
    "last": None,
    "subject": "",
}


def set_state(**kw):
    with lock:
        state.update(kw)


def row_subject(r):
    return r[7].strip() if len(r) > 7 else ""        # old rows have no subject


def read_attendance(subject, date=None):
    rows = []
    if os.path.exists(la.ATTENDANCE_FILE):
        with open(la.ATTENDANCE_FILE, newline="") as f:
            for r in csv.reader(f):
                if len(r) >= 6 and row_subject(r).lower() == subject.lower() \
                        and (date is None or r[2] == date):
                    rows.append({"key": r[0], "name": r[1], "date": r[2], "time": r[3],
                                 "id": r[4], "score": r[5],
                                 "day": r[6] if len(r) > 6 else "", "subject": row_subject(r)})
    return rows


def mark_subject(key, score, subject):
    """Same as la.mark_attendance, but one mark per student, per subject, per day."""
    name, _, student_id = key.rpartition("_")
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    if any(r["key"] == key for r in read_attendance(subject, today)):
        return False
    with open(la.ATTENDANCE_FILE, "a", newline="") as f:
        csv.writer(f).writerow([key, name.replace("_", " "), today, now.strftime("%H:%M:%S"),
                                student_id, round(score, 3), now.strftime("%A"), subject])
    return True


def read_subjects():
    if os.path.exists(SUBJECTS_FILE):
        with open(SUBJECTS_FILE, encoding="utf-8") as f:
            return [s.strip() for s in f if s.strip()]
    return []


def remember_subject(subject):
    if subject.lower() not in [s.lower() for s in read_subjects()]:
        with open(SUBJECTS_FILE, "a", encoding="utf-8") as f:
            f.write(subject + "\n")


def read_roster():
    out = []
    if os.path.exists(ROSTER_FILE):
        with open(ROSTER_FILE, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sid = (r.get("student_id") or "").strip()
                if sid:
                    out.append({"id": sid, "name": (r.get("name") or "").strip(),
                                "email": (r.get("email") or "").strip()})
    return out


# ---------------- absent emails ----------------
def valid_email(e):
    return bool(e) and "@" in e and " " not in e and "." in e.split("@")[-1]


def sent_before(date):
    done = set()
    if os.path.exists(MAIL_LOG):
        with open(MAIL_LOG, newline="", encoding="utf-8") as f:
            for r in csv.reader(f):
                if len(r) >= 6 and r[0] == date and r[5] == "sent":
                    done.add((r[1].lower(), r[2].lower()))
    return done


def mail_plan(subject):
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    here = {p["id"].lower() for p in read_attendance(subject, today)}
    done = sent_before(today)
    plan = {"to_send": [], "no_email": [], "already_sent": []}
    for s in read_roster():
        if s["id"].lower() in here:
            continue
        if not valid_email(s["email"]):
            plan["no_email"].append(s)
        elif (subject.lower(), s["id"].lower()) in done:
            plan["already_sent"].append(s)
        else:
            plan["to_send"].append(s)
    return plan


def log_mail(subject, s, status):
    now = datetime.now()
    with open(MAIL_LOG, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([now.strftime("%Y-%m-%d"), subject, s["id"], s["name"],
                                s["email"], status, now.strftime("%H:%M:%S")])


def build_message(sender, s, subject):
    now = datetime.now()
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = s["email"]
    msg["Subject"] = f"Absent: {subject} - {now.strftime('%d %b %Y')}"
    msg.set_content(
        f"Dear {s['name'] or 'student'},\n\n"
        f"You were marked absent for {subject} on {now.strftime('%A, %d %B %Y')}.\n"
        f"If this is a mistake, please contact your teacher.\n\n"
        f"- Vaani Verify attendance system\n")
    return msg


def loop():
    set_state(running=True)
    try:
        while not stop_event.is_set():
            code = "".join(random.choices("0123456789", k=la.CHALLENGE_DIGITS))
            set_state(phase="waiting", code=" ".join(code), kind="info",
                      message="Stay quiet for 1 second, then read the digits.")
            audio = la.record_utterance()
            if stop_event.is_set():
                break
            set_state(phase="checking", kind="info", message="Checking...")
            audio = la.clean(audio)
            heard = la.spoken_digits(audio)
            if heard != code:
                set_state(kind="bad", message=f"Wrong or unclear digits (heard: {heard or 'nothing'}). Try again.")
                continue
            result, msg = la.identify(audio, database)
            if result:
                key, score = result
                name = key.rpartition("_")[0].replace("_", " ")
                new = mark_subject(key, score, state["subject"])
                text = f"{name} - attendance marked" if new else f"{name} - already marked today"
                set_state(kind="ok", message=text,
                          last={"name": name, "score": round(score, 2)})
            else:
                set_state(kind="bad", message=msg)
            stop_event.wait(la.COOLDOWN_SEC)
    except Exception as e:                       # show the problem on the page instead of dying silently
        set_state(kind="bad", message=f"Error: {e}")
    finally:
        set_state(running=False, phase="idle", code="")


@app.route("/api/start", methods=["POST"])
def start():
    global worker, database
    if worker and worker.is_alive():
        return jsonify(ok=True)
    subject = ((request.get_json(silent=True) or {}).get("subject") or "").strip()
    if not subject:
        return jsonify(ok=False, error="Choose or type a subject first."), 400
    remember_subject(subject)
    set_state(subject=subject)
    database = la.load_database()
    stop_event.clear()
    worker = threading.Thread(target=loop, daemon=True)
    worker.start()
    return jsonify(ok=True)


@app.route("/api/stop", methods=["POST"])
def stop():
    stop_event.set()
    set_state(message="Stopping after the current check...")
    return jsonify(ok=True)


@app.route("/api/state")
def get_state():
    now = datetime.now()
    subject = (request.args.get("subject") or "").strip()
    present = read_attendance(subject, now.strftime("%Y-%m-%d")) if subject else []
    here = {p["id"].lower() for p in present}
    roster = read_roster()
    absent = [s for s in roster if s["id"].lower() not in here]
    with lock:
        s = dict(state)
    absent = [{"id": a["id"], "name": a["name"]} for a in absent]
    everyone = [{"id": r["id"], "name": r["name"],
                 "status": "Present" if r["id"].lower() in here else ("Absent" if subject else "-")}
                for r in roster]
    return jsonify(state=s, present=present, absent=absent, roster_size=len(roster),
                   everyone=everyone,
                   subjects=read_subjects(),
                   today=now.strftime("%A, %d %B %Y"))


@app.route("/api/mail/preview")
def mail_preview():
    subject = (request.args.get("subject") or "").strip()
    if not subject:
        return jsonify(error="Choose or type a subject first."), 400
    p = mail_plan(subject)
    return jsonify(
        to_send=[{"id": s["id"], "name": s["name"], "email": s["email"]} for s in p["to_send"]],
        no_email=[{"id": s["id"], "name": s["name"]} for s in p["no_email"]],
        already_sent=[{"id": s["id"], "name": s["name"]} for s in p["already_sent"]],
        configured=bool(os.environ.get("GMAIL_ADDRESS") and os.environ.get("GMAIL_APP_PASSWORD")),
        running=state["running"])


@app.route("/api/mail/send", methods=["POST"])
def mail_send():
    subject = ((request.get_json(silent=True) or {}).get("subject") or "").strip()
    if not subject:
        return jsonify(error="Choose or type a subject first."), 400
    if state["running"]:
        return jsonify(error="Click Stop first, so nobody is marked absent while class is still marking."), 409
    sender = os.environ.get("GMAIL_ADDRESS", "")
    password = os.environ.get("GMAIL_APP_PASSWORD", "")
    if not sender or not password:
        return jsonify(error="Gmail is not set up. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in the "
                             "PowerShell window, then restart app.py."), 400
    plan = mail_plan(subject)
    if not plan["to_send"]:
        return jsonify(sent=0, failed=[], skipped_no_email=len(plan["no_email"]),
                       already_sent=len(plan["already_sent"]))
    sent, failed = 0, []
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(),
                              timeout=30) as server:
            server.login(sender, password)
            for s in plan["to_send"]:
                try:
                    server.send_message(build_message(sender, s, subject))
                    log_mail(subject, s, "sent")
                    sent += 1
                except Exception as e:
                    log_mail(subject, s, "failed")
                    failed.append({"name": s["name"], "error": str(e)[:100]})
    except smtplib.SMTPAuthenticationError:
        return jsonify(error="Gmail login failed. Check the 16-character app password."), 400
    except Exception as e:
        return jsonify(error=f"Could not reach Gmail (is the internet on?): {str(e)[:120]}"), 502
    return jsonify(sent=sent, failed=failed, skipped_no_email=len(plan["no_email"]),
                   already_sent=len(plan["already_sent"]))


@app.route("/report.csv")
def report():
    """Download every attendance row for one subject (all dates)."""
    subject = (request.args.get("subject") or "").strip()
    out = ["Date,Day,Time,Student ID,Name,Subject,Score"]
    for r in read_attendance(subject):
        out.append(",".join(f'"{v}"' for v in (r["date"], r["day"], r["time"], r["id"],
                                               r["name"], r["subject"], r["score"])))
    fname = "attendance_" + "".join(c if c.isalnum() else "_" for c in subject) + ".csv"
    return Response("\n".join(out), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={fname}"})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vaani Verify</title>
<style>
:root{--bg:#f5f6fa;--card:#fff;--ink:#1d2433;--mute:#6b7488;--line:#e3e6ee;--brand:#3b5bdb;--ok:#2b8a3e;--okbg:#e6f6ea;--bad:#c92a2a;--badbg:#fdecec;--infobg:#eef1fb}
@media (prefers-color-scheme:dark){:root{--bg:#12151c;--card:#1b202b;--ink:#e8ebf3;--mute:#98a1b5;--line:#2a3140;--brand:#7c97ff;--ok:#69db7c;--okbg:#183223;--bad:#ff8787;--badbg:#3a1d1d;--infobg:#202842}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:20px 16px 40px}
h1{margin:0 0 2px;font-size:26px}.sub{color:var(--mute);margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;margin-bottom:16px}
.digits{font-size:clamp(40px,10vw,76px);letter-spacing:.18em;font-weight:700;text-align:center;min-height:1.2em;font-variant-numeric:tabular-nums}
.status{text-align:center;padding:12px;border-radius:10px;margin-top:10px;font-weight:600;background:var(--infobg)}
.status.ok{background:var(--okbg);color:var(--ok)}.status.bad{background:var(--badbg);color:var(--bad)}
.row{display:flex;gap:10px;justify-content:center;margin-top:14px}
button{font:inherit;font-weight:600;border:0;border-radius:10px;padding:11px 26px;cursor:pointer;background:var(--brand);color:#fff}
button.stop{background:transparent;color:var(--bad);border:1.5px solid var(--bad)}
button:disabled{opacity:.4;cursor:not-allowed}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:760px){.grid{grid-template-columns:1fr}}
h2{margin:0 0 10px;font-size:18px}.count{color:var(--mute);font-weight:400}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:7px 6px;border-bottom:1px solid var(--line)}th{color:var(--mute);font-weight:600}
.empty{color:var(--mute);padding:8px 0}
button.ghost{background:transparent;color:var(--brand);border:1.5px solid var(--brand)}
.mailnote{margin-top:12px;font-size:14px;white-space:pre-line;color:var(--mute)}
.meta{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;margin-bottom:12px;color:var(--mute)}
.meta input{font:inherit;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);min-width:200px}
.meta a{color:var(--brand);font-weight:600}
</style></head><body><div class="wrap">
<h1>Vaani Verify</h1><div class="sub">Voice attendance - runs fully offline on this computer</div>
<div class="card">
  <div class="meta"><span id="today"></span>
    <label>Subject <input id="subject" list="subjects" placeholder="e.g. Data Structures" autocomplete="off"></label>
    <datalist id="subjects"></datalist>
    <a id="dl" href="#">Download report</a></div>
  <div class="digits" id="digits">-</div>
  <div class="status" id="status">Press Start to begin.</div>
  <div class="row"><button id="go">Start</button><button id="stop" class="stop" disabled>Stop</button></div>
</div>
<div class="grid">
  <div class="card"><h2>Present today <span class="count" id="pc"></span></h2><div id="present"></div></div>
  <div class="card"><h2>Absent <span class="count" id="ac"></span></h2><div id="absent"></div>
    <div class="row" style="justify-content:flex-start"><button id="pv" class="ghost">Preview emails</button>
      <button id="sm">Send emails</button></div>
    <div id="mailnote" class="mailnote"></div></div>
</div>
<div class="card"><h2>All students <span class="count" id="ec"></span></h2><div id="everyone"></div></div>
</div>
<script>
const $=id=>document.getElementById(id);
function table(el,rows,cols){el.textContent="";if(!rows.length){const d=document.createElement("div");d.className="empty";d.textContent="Nobody yet";el.appendChild(d);return}
 rows=rows.map((r,i)=>Object.assign({n:i+1},r));
 const t=document.createElement("table"),h=t.insertRow();cols.forEach(c=>{const th=document.createElement("th");th.textContent=c[0];h.appendChild(th)});
 rows.forEach(r=>{const tr=t.insertRow();cols.forEach(c=>{tr.insertCell().textContent=r[c[1]]})});el.appendChild(t)}
let filled=false;
async function poll(){try{const subj=$("subject").value.trim();
 const j=await (await fetch("/api/state?subject="+encodeURIComponent(subj))).json(),s=j.state;
 $("today").textContent=j.today;
 const dl=$("subjects");dl.textContent="";j.subjects.forEach(x=>{const o=document.createElement("option");o.value=x;dl.appendChild(o)});
 if(!filled&&s.subject){$("subject").value=s.subject;filled=true}
 $("subject").disabled=s.running;$("dl").href="/report.csv?subject="+encodeURIComponent(subj);
 $("digits").textContent=s.code||"-";$("status").textContent=s.message;$("status").className="status "+(s.kind==="info"?"":s.kind);
 $("go").disabled=s.running;$("stop").disabled=!s.running;
 table($("present"),j.present,[["Name","name"],["Time","time"],["Score","score"]]);
 table($("absent"),j.absent,[["ID","id"],["Name","name"]]);
 table($("everyone"),j.everyone,[["#","n"],["ID","id"],["Name","name"],["Status","status"]]);
 $("ec").textContent="("+j.everyone.length+")";
 $("pc").textContent="("+j.present.length+")";$("ac").textContent="("+j.absent.length+" of "+j.roster_size+")";
}catch(e){$("status").textContent="Server not reachable";$("status").className="status bad"}}
const note=t=>{$("mailnote").textContent=t};
async function mailPlan(){const subj=$("subject").value.trim();
 const r=await fetch("/api/mail/preview?subject="+encodeURIComponent(subj));const j=await r.json();
 if(!r.ok){note(j.error);return null}return j}
const names=a=>a.map(x=>x.name||x.id).join(", ")||"nobody";
$("pv").onclick=async()=>{const j=await mailPlan();if(!j)return;
 note("Will email ("+j.to_send.length+"): "+names(j.to_send)+"\nNo email address ("+j.no_email.length+"): "+names(j.no_email)+
 "\nAlready emailed today ("+j.already_sent.length+"): "+names(j.already_sent)+(j.configured?"":"\n\nGmail is not set up yet (GMAIL_ADDRESS / GMAIL_APP_PASSWORD).")+
 (j.running?"\n\nClick Stop before sending.":""))};
$("sm").onclick=async()=>{const j=await mailPlan();if(!j)return;
 if(!j.to_send.length){note("Nobody to email. No email address: "+j.no_email.length+", already emailed today: "+j.already_sent.length);return}
 if(!confirm("Send absent emails for "+$("subject").value.trim()+" to "+j.to_send.length+" student(s)?\n\n"+names(j.to_send)))return;
 note("Sending...");const r=await fetch("/api/mail/send",{method:"POST",headers:{"Content-Type":"application/json"},
  body:JSON.stringify({subject:$("subject").value.trim()})});const k=await r.json();
 if(!r.ok){note(k.error);return}
 note("Sent: "+k.sent+(k.failed.length?"\nFailed: "+k.failed.map(f=>f.name+" ("+f.error+")").join("; "):"")+
  "\nNo email address: "+k.skipped_no_email+"\nAlready emailed today: "+k.already_sent)};
$("go").onclick=async()=>{const r=await fetch("/api/start",{method:"POST",headers:{"Content-Type":"application/json"},
 body:JSON.stringify({subject:$("subject").value.trim()})});
 if(!r.ok){const j=await r.json();$("status").textContent=j.error;$("status").className="status bad"}};$("stop").onclick=()=>fetch("/api/stop",{method:"POST"});
setInterval(poll,700);poll();
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


if __name__ == "__main__":
    print("\n Open http://localhost:5000 in your browser. Press Ctrl+C here to quit.\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)