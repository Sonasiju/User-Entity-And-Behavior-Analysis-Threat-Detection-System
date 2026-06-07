import json
import random
from datetime import datetime, timedelta

# ============================================================
# THEORY IN CODE:
# We're creating behavioral profiles for 3 users.
# Each profile defines what "normal" looks like for that person.
# This is exactly what your ML model will learn automatically later.
# For now, WE define it manually so we understand the concept.
# ============================================================

USER_PROFILES = {
    "alice": {
        "role": "HR Manager",
        "normal_hours": (9, 18),          # works 9am to 6pm
        "normal_ip": "192.168.1.10",
        "allowed_folders": ["C:/HR/", "C:/Shared/"],
        "max_download_mb": 100,            # never downloads more than 100MB
        "login_frequency": "daily"
    },
    "bob": {
        "role": "Software Engineer",
        "normal_hours": (10, 22),          # works late sometimes
        "normal_ip": "192.168.1.20",
        "allowed_folders": ["C:/Code/", "C:/Shared/", "C:/Docs/"],
        "max_download_mb": 500,            # downloads large code repos
        "login_frequency": "daily"
    },
    "carol": {
        "role": "Intern",
        "normal_hours": (9, 17),           # strict office hours
        "normal_ip": "192.168.1.30",
        "allowed_folders": ["C:/Shared/"],
        "max_download_mb": 50,             # limited access
        "login_frequency": "daily"
    }
}

# ============================================================
# THEORY IN CODE:
# This function calculates a risk score manually.
# Later, your autoencoder will replace this with learned scoring.
# But understanding manual scoring helps you evaluate if your
# ML model is making sense.
# ============================================================

def calculate_risk_score(log, profile):
    score = 0
    reasons = []

    # Check 1: Is it outside working hours?
    start_hour, end_hour = profile["normal_hours"]
    if not (start_hour <= log["hour_of_day"] <= end_hour):
        score += 20
        reasons.append("outside normal working hours")

    # Check 2: Is the IP address unusual?
    if log["source_ip"] != profile["normal_ip"]:
        score += 25
        reasons.append("unusual IP address")

    # Check 3: Is the download volume too high?
    if log.get("data_mb", 0) > profile["max_download_mb"]:
        score += 30
        reasons.append(f"high data volume: {log.get('data_mb')}MB")

    # Check 4: Is the folder access suspicious?
    resource = log.get("resource", "")
    allowed = any(resource.startswith(f) for f in profile["allowed_folders"])
    if not allowed and resource:
        score += 15
        reasons.append(f"accessed restricted folder: {resource}")

    # Check 5: Bulk download action
    if log["action"] == "bulk_download":
        score += 10
        reasons.append("bulk download action")

    return score, reasons


# ============================================================
# THEORY IN CODE:
# generate_normal_log() creates a realistic "everyday" log.
# generate_attack_log() simulates an insider threat scenario.
# We'll use both to test our system throughout the project.
# ============================================================

def generate_normal_log(user_id, timestamp):
    profile = USER_PROFILES[user_id]
    start, end = profile["normal_hours"]

    actions = ["file_read", "file_write", "login", "logout", "email_sent"]
    folders = profile["allowed_folders"]

    log = {
        "timestamp": timestamp.isoformat(),
        "user_id": user_id,
        "action": random.choice(actions),
        "resource": random.choice(folders) + "document.docx",
        "source_ip": profile["normal_ip"],
        "hour_of_day": timestamp.hour,
        "data_mb": round(random.uniform(0.1, profile["max_download_mb"] * 0.5), 2),
        "is_working_hours": start <= timestamp.hour <= end
    }

    score, reasons = calculate_risk_score(log, profile)
    log["risk_score"] = score
    log["risk_reasons"] = reasons
    return log


def generate_attack_log(user_id, timestamp):
    """
    Simulates 3 classic insider threat scenarios:
    1. Data exfiltration - bulk download of sensitive files
    2. Privilege abuse - accessing folders outside your role
    3. Off-hours access - working at 3am suspiciously
    """
    profile = USER_PROFILES[user_id]

    scenarios = [
        {
            "action": "bulk_download",
            "resource": "C:/CONFIDENTIAL/employee_data/",
            "source_ip": profile["normal_ip"],
            "data_mb": round(random.uniform(500, 2000), 2),
            "hour_of_day": random.randint(1, 5),  # middle of night
        },
        {
            "action": "file_read",
            "resource": "C:/FINANCE/payroll_2026.xlsx",
            "source_ip": "45.33.32.156",  # external/unknown IP
            "data_mb": round(random.uniform(10, 50), 2),
            "hour_of_day": timestamp.hour,
        },
        {
            "action": "bulk_download",
            "resource": "C:/HR/all_records/",
            "source_ip": profile["normal_ip"],
            "data_mb": round(random.uniform(200, 800), 2),
            "hour_of_day": random.randint(22, 23),  # late night
        }
    ]

    scenario = random.choice(scenarios)
    log = {
        "timestamp": timestamp.isoformat(),
        "user_id": user_id,
        **scenario,
        "is_working_hours": 9 <= scenario["hour_of_day"] <= 18
    }

    score, reasons = calculate_risk_score(log, profile)
    log["risk_score"] = score
    log["risk_reasons"] = reasons
    return log


# ============================================================
# MAIN: Simulate one full day of logs
# ============================================================

def simulate_day(date):
    logs = []
    base = datetime.combine(date, datetime.min.time())

    for user_id in USER_PROFILES:
        # Generate 10 normal logs spread across the day
        for _ in range(10):
            hours_offset = random.randint(0, 23)
            timestamp = base + timedelta(hours=hours_offset,
                                         minutes=random.randint(0, 59))
            logs.append(generate_normal_log(user_id, timestamp))

        # Inject 1 suspicious log per user
        # (In real life, maybe 1 in 1000 events is suspicious)
        attack_time = base + timedelta(hours=random.randint(0, 23))
        logs.append(generate_attack_log(user_id, attack_time))

    # Sort all logs by timestamp
    logs.sort(key=lambda x: x["timestamp"])
    return logs


# ============================================================
# RUN IT
# ============================================================

if __name__ == "__main__":
    today = datetime.now().date()
    all_logs = simulate_day(today)

    print(f"Generated {len(all_logs)} log entries\n")
    print("=" * 60)

    # Show all logs with their risk scores
    high_risk = []
    for log in all_logs:
        risk = log["risk_score"]
        level = "🟢 NORMAL" if risk < 30 else "🟡 LOW" if risk < 60 else "🔴 HIGH RISK"
        print(f"{level} | {log['user_id']:6} | {log['action']:15} | Score: {risk:3} | Hour: {log['hour_of_day']:2}h")
        if log["risk_reasons"]:
            print(f"         Reasons: {', '.join(log['risk_reasons'])}")
        if risk >= 60:
            high_risk.append(log)

    print("\n" + "=" * 60)
    print(f"🚨 HIGH RISK EVENTS DETECTED: {len(high_risk)}")
    for log in high_risk:
        print(f"\n→ User: {log['user_id']}")
        print(f"  Action: {log['action']}")
        print(f"  Resource: {log['resource']}")
        print(f"  Risk Score: {log['risk_score']}")
        print(f"  Why: {', '.join(log['risk_reasons'])}")