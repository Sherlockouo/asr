# VoiceInject Backend

From the repo root, use the portable launcher:

```sh
./scripts/backend.sh start
./scripts/backend.sh status
./scripts/backend.sh logs
./scripts/backend.sh stop
```

The launcher creates `backend/.venv` when needed, writes a LaunchAgent with the
current checkout path, reads optional overrides from `backend/.env`, and starts
the API on `http://127.0.0.1:9091`.

For foreground or non-macOS deployment:

```sh
./scripts/backend.sh run
```
