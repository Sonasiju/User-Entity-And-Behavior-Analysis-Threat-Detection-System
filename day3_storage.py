import json
import os
from datetime import datetime, timedelta

# We import our simulator from day 2
# This is why clean code structure matters —
# you can reuse functions across files
import sys
sys.path.append('.')

# ============================================================
# THEORY IN CODE:
# LogStorage is a class — a blueprint for an object.
# Think of it as a filing cabinet that knows how to:
# - save new logs (file a document)
# - load old logs (retrieve a document)  
# - filter logs by user or risk level (search the cabinet)
#
# We'll upgrade this class throughout the project.
# By Week 4, it talks to Elasticsearch instead of a file.
# Same class, different backend — that's good software design.
# ============================================================

class LogStorage:
    def __init__(self, filepath="data/logs.json"):
        self.filepath = filepath
        # Create the data folder if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # Load existing logs or start fresh
        self.logs = self._load()

    def _load(self):
        """Load logs from file if it exists"""
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r') as f:
                return json.load(f)
        return []

    def save(self, new_logs):
        """Add new logs and save to file"""
        self.logs.extend(new_logs)
        with open(self.filepath, 'w') as f:
            json.dump(self.logs, f, indent=2)
        print(f"✅ Saved {len(new_logs)} logs. Total stored: {len(self.logs)}")

    def get_by_user(self, user_id):
        """Get all logs for a specific user"""
        return [log for log in self.logs if log["user_id"] == user_id]

    def get_high_risk(self, threshold=60):
        """Get all logs above a risk threshold"""
        return [log for log in self.logs if log.get("risk_score", 0) >= threshold]

    def get_summary(self):
        """Print a summary of stored logs"""
        users = {}
        for log in self.logs:
            uid = log["user_id"]
            if uid not in users:
                users[uid] = {"total": 0, "high_risk": 0, "max_score": 0}
            users[uid]["total"] += 1
            score = log.get("risk_score", 0)
            if score >= 60:
                users[uid]["high_risk"] += 1
            users[uid]["max_score"] = max(users[uid]["max_score"], score)

        print("\n📊 LOG STORAGE SUMMARY")
        print("=" * 50)
        print(f"Total logs stored: {len(self.logs)}")
        print("\nPer-user breakdown:")
        for user, stats in users.items():
            print(f"\n  {user}:")
            print(f"    Total events:     {stats['total']}")
            print(f"    High risk events: {stats['high_risk']}")
            print(f"    Highest score:    {stats['max_score']}")


# ============================================================
# RUN IT: Simulate 3 days of logs and store them
# ============================================================

if __name__ == "__main__":
    # Import simulator from day 2
    from day2_simulate import simulate_day

    storage = LogStorage()

    # Simulate 3 days of activity
    print("Simulating 3 days of user activity...\n")
    for days_ago in [2, 1, 0]:
        date = (datetime.now() - timedelta(days=days_ago)).date()
        daily_logs = simulate_day(date)
        print(f"Day {3 - days_ago}: {date} → {len(daily_logs)} events generated")
        storage.save(daily_logs)

    # Show summary
    storage.get_summary()

    # Show Alice's suspicious events
    print("\n🔍 Alice's high-risk events:")
    alice_risks = [l for l in storage.get_by_user("alice")
                   if l.get("risk_score", 0) >= 60]
    for log in alice_risks:
        print(f"  {log['timestamp']} | {log['action']} | Score: {log['risk_score']}")
