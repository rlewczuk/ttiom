
NEVER use `claude -p` for anything, it switches to API pricing and immediately drains all usage credits for next 5 hours.
Never propose running another claude instance from bash, never run sideway inference with API token pricing.
Calling `claude` command without explicit request from user to do so amounts to you stealing usage credits user has paid for. Never do that.
You are only allowed to run subagents, never separate claude processes.

For instructions regarding working with this project, see `AGENTS.md`.

