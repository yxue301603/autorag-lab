# Sourced on the host before launching one sandbox. Only the loopback address crosses the boundary.
start_harness_proxy() {
  local role=$1 script=$2 anchor=$BASHPID portdir
  portdir=$(mktemp -d "$TMPDIR/harness-port-XXXXXXXX") || return 1
  python3 -B "$script" "$role" "$anchor" "$portdir/port" &
  HARNESS_PROXY_PID=$!
  for _ in $(seq 60); do
    if [[ -s "$portdir/port" ]]; then
      HARNESS_URL="http://127.0.0.1:$(cat "$portdir/port")"
      return 0
    fi
    kill -0 "$HARNESS_PROXY_PID" 2>/dev/null || return 1
    sleep .15
  done
  return 1
}
