# Auth notes

We store session tokens in httpOnly cookies. Refresh tokens rotate on each use.

Do not log raw tokens — the middleware strips them from request dumps.
