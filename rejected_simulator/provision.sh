#!/bin/sh
# Run as root on Devlink. Separate credentials, never copies the trading .env.
set -eu
umask 077
cd "$(dirname "$0")"
install -d -m 0700 -o 65532 -g 65532 /var/lib/mastertrading-rejected/long-lab
for a in main eudy; do
  case "$a" in
    main) container=trading_bot-postgres-1; expected=mastertrading ;;
    eudy) container=trading_bot_eudy-postgres-1; expected=mastertrading_eudy ;;
  esac
  sql() {
    docker exec -i "$container" sh -c 'exec psql -X -qAt -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
  }
  test "$(echo 'select current_database();' | sql)" = "$expected"
  target=/opt/trading_bot
  if [ "$a" = eudy ]; then target=/opt/trading_bot_eudy; fi
  install -d -m 0755 -o 65532 -g 65532 "$target/reports/rejected"
  root=/var/lib/mastertrading-rejected/$a
  install -d -m 0700 "$root"
  install -d -m 0700 -o 65532 -g 65532 "$root/data"
  if [ ! -s "$root/reader" ]; then
    sql > "$root/reader.new" <<'SQL'
BEGIN;
SELECT replace(gen_random_uuid()::text || gen_random_uuid()::text,'-','') AS pw \gset
CREATE ROLE replay_reader LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT CONNECTION LIMIT 3 PASSWORD :'pw';
\echo :pw
COMMIT;
SQL
    test "$(wc -c < "$root/reader.new")" -eq 65
    chmod 0400 "$root/reader.new"
    chown 65532:65532 "$root/reader.new"
    mv "$root/reader.new" "$root/reader"
  fi
  sql < views.sql
  test "$(sql <<'SQL'
SELECT NOT has_table_privilege('replay_reader','public.core_exchangecredential','SELECT')
  AND NOT has_table_privilege('replay_reader','public.execution_order','INSERT')
  AND NOT has_table_privilege('replay_reader','public.signals_signal','UPDATE')
  AND has_table_privilege('replay_reader','replay.signals','SELECT');
SQL
)" = t
  echo "Read-only views ready for $a"
done
