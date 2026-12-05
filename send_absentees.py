import csv
import os
import pickle
import smtplib
import sys
from datetime import datetime
from email.message import EmailMessage

ROSTER_FILE = "roster.csv"
ATTENDANCE_FILE = "attendance.csv"
SENT_LOG = "absent_mail_log.csv"
CLASS_NAME = "Your Class Name"       # change this

GMAIL_ADDRESS = os.environ.get("GMAIL_ADDRESS")
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD")


def load_roster():
    rows = []
    with open(ROSTER_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append({k.strip().lower(): (v or "").strip()
                         for k, v in row.items() if k is not None})
    return rows

def present_ids(date_today):
    ids = set()
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, newline="") as f:
            for r in csv.reader(f):
                if len(r) >= 5 and r[2] == date_today:
                    ids.add(r[4].strip().lower())
    return ids


def mailed_ids(date_today):
    ids = set()
    if os.path.exists(SENT_LOG):
        with open(SENT_LOG, newline="") as f:
            for r in csv.reader(f):
                if len(r) >= 2 and r[0] == date_today:
                    ids.add(r[1].lower())
    return ids


def enrolled_ids():
    if not os.path.exists("voice_database.pkl"):
        return set()
    with open("voice_database.pkl", "rb") as f:
        return {k.rpartition("_")[2].lower() for k in pickle.load(f)}


def build_message(student, date_today):
    msg = EmailMessage()
    msg["Subject"] = f"Absent today - {CLASS_NAME} ({date_today})"
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = student["email"]
    msg.set_content(
        f"Hello {student['name']},\n\n"
        f"You were marked absent for {CLASS_NAME} on {date_today}.\n"
        f"If you attended and your voice was not recognized, please contact your teacher.\n\n"
        f"- Vaani Verify Attendance System"
    )
    return msg


def main():
    send = "--send" in sys.argv
    date_today = datetime.now().strftime("%Y-%m-%d")

    roster = load_roster()
    present = present_ids(date_today)
    enrolled = enrolled_ids()
    already = mailed_ids(date_today)

    absent = [s for s in roster if s["student_id"].lower() not in present]
    not_enrolled = [s for s in roster if s["student_id"].lower() not in enrolled]

    print(f"\nDate: {date_today}")
    print(f"Roster: {len(roster)} | Present: {len(roster) - len(absent)} | Absent: {len(absent)}")
    for s in absent:
        print(f"  Absent: {s['name']} ({s['student_id']}) -> {s.get('email') or 'NO EMAIL'}")

    if not_enrolled:
        print(f"\nWarning: {len(not_enrolled)} roster students have no voice enrolled, so they "
              "can never be marked present:")
        for s in not_enrolled:
            print(f"  {s['name']} ({s['student_id']})")

    if not send:
        print("\nPreview only. Nothing was sent. Run with --send to email the absent students.")
        return

    if not GMAIL_ADDRESS or not GMAIL_APP_PASSWORD:
        raise SystemExit("Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD first.")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        for s in absent:
            sid = s["student_id"].lower()
            if sid in already:
                print(f"  Skipped {s['name']}: already emailed today")
                continue
            if not s.get("email"):
                print(f"  Skipped {s['name']}: no email in roster")
                continue
            server.send_message(build_message(s, date_today))
            with open(SENT_LOG, "a", newline="") as f:
                csv.writer(f).writerow([date_today, sid, s["email"]])
            print(f"  Emailed {s['name']}")


if __name__ == "__main__":
    main()