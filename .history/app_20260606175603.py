import json
from datetime import datetime

# Simulating what a real log entry looks like
log_entry = {
    "timestamp": datetime.now().isoformat(),
    "user_id": "alice",
    "action": "file_access",
    "resource": "C:/HR/salaries.xlsx",
    "source_ip": "192.168.1.10",
    "hour_of_day": datetime.now().hour,
    "is_working_hours": 9 <= datetime.now().hour <= 18
}

print(json.dumps(log_entry, indent=2))

# Now simulate something SUSPICIOUS
suspicious_log = {
    "timestamp": datetime.now().isoformat(),
    "user_id": "alice",
    "action": "bulk_download",
    "resource": "C:/CONFIDENTIAL/",
    "source_ip": "192.168.1.10",
    "hour_of_day": 2,  # 2 AM — unusual!
    "is_working_hours": False
}

print("\nSuspicious event:")
print(json.dumps(suspicious_log, indent=2))