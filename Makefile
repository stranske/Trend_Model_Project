.PHONY: lock

# Renovate replays this command on Linux. Its parser needs --flag=value, and
# does not support --python-platform. Pass the platform only to local uv so
# running make lock on macOS still produces the same concrete Linux lock.
LOCK_COMMAND := uv pip compile pyproject.toml --extra=app --extra=dev --extra=notebooks --extra=llm --python-version=3.14 --output-file=requirements.lock

# Requires uv: pip install uv
lock:
	@command -v uv >/dev/null 2>&1 || { echo >&2 "Error: 'uv' is not installed. Please run 'pip install uv'."; exit 1; }
	$(LOCK_COMMAND) --python-platform=linux --custom-compile-command "$(LOCK_COMMAND)"
