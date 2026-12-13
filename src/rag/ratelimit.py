"""In-memory limits for a public demo: per-IP sliding window plus a global daily cap.
Single-process only, which is what a one-container demo runs; use Redis for multi-replica deploys."""
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_ip_per_hour: int, daily_cap: int, clock=time.time):
        self.per_ip, self.daily_cap, self.clock = per_ip_per_hour, daily_cap, clock
        self.hits: dict[str, deque] = defaultdict(deque)
        self.day, self.day_count = None, 0

    def check(self, ip: str) -> str | None:
        """Returns None if allowed (and records the hit), else a human-readable reason."""
        now = self.clock()
        today = time.strftime("%Y-%m-%d", time.gmtime(now))
        if today != self.day:
            self.day, self.day_count = today, 0
        if self.day_count >= self.daily_cap:
            return "The demo has reached today's question limit. Please try again tomorrow."
        q = self.hits[ip]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= self.per_ip:
            wait = int(3600 - (now - q[0])) // 60 + 1
            return f"Rate limit reached ({self.per_ip} questions per hour). Try again in about {wait} minutes."
        q.append(now)
        self.day_count += 1
        return None
