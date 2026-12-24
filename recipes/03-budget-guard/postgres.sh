#!/bin/sh
# The same UPDATE on a real PostgreSQL, from twenty connections at once: five must pass. Needs Docker.
set -e
name=budget-guard-postgres
docker run -d --rm --name $name -e POSTGRES_HOST_AUTH_METHOD=trust postgres:17-alpine >/dev/null
trap 'docker stop $name >/dev/null' EXIT
until docker exec $name psql -U postgres -h 127.0.0.1 -qc 'SELECT 1' >/dev/null 2>&1; do sleep 1; done
docker exec $name psql -U postgres -qc "
  CREATE TABLE budgets (user_id TEXT PRIMARY KEY, cap INTEGER NOT NULL,
    spent INTEGER NOT NULL DEFAULT 0, held INTEGER NOT NULL DEFAULT 0);
  INSERT INTO budgets (user_id, cap) VALUES ('ada', 6000)"
docker exec $name sh -c '
  for i in $(seq 20); do
    psql -U postgres -c "UPDATE budgets SET held = held + 1200
      WHERE user_id = '"'ada'"' AND spent + held + 1200 <= cap" &
  done
  wait' | sort | uniq -c # "UPDATE 1" passed, "UPDATE 0" was refused
