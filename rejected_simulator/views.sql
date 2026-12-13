BEGIN;
CREATE SCHEMA IF NOT EXISTS replay;
REVOKE ALL ON SCHEMA replay FROM PUBLIC;
CREATE OR REPLACE VIEW replay.signals AS
SELECT s.id, floor(extract(epoch FROM s.ts))::bigint AS ts, i.symbol, s.strategy,
       coalesce(s.payload_json#>>'{reasons,session}','') AS session,
       coalesce(nullif(s.payload_json->>'net_score','')::double precision,s.score,0) AS score,
       CASE WHEN jsonb_typeof(s.payload_json#>'{reasons,module_rows}')='array'
                    AND s.payload_json#>'{reasons,module_rows}' <> '[]'::jsonb
            THEN ARRAY(SELECT lower(x->>'module') FROM jsonb_array_elements(
                s.payload_json#>'{reasons,module_rows}') x WHERE x->>'module' IS NOT NULL)
            WHEN jsonb_typeof(s.payload_json#>'{reasons,active_modules}')='array'
            THEN ARRAY(SELECT lower(x) FROM jsonb_array_elements_text(
                s.payload_json#>'{reasons,active_modules}') x)
            ELSE ARRAY[]::text[] END AS modules
FROM public.signals_signal s JOIN public.core_instrument i ON i.id=s.instrument_id;
CREATE OR REPLACE VIEW replay.orders AS
SELECT o.id,floor(extract(epoch FROM o.created_at))::bigint AS ts,i.symbol,o.correlation_id,o.status
FROM public.execution_order o JOIN public.core_instrument i ON i.id=o.instrument_id
WHERE NOT o.reduce_only;
CREATE OR REPLACE VIEW replay.blocks AS
SELECT id, CASE WHEN kind='entry_blocked' THEN details_json->>'signal_id' END AS sid,
       CASE WHEN kind='entry_blocked' THEN left(details_json->>'reason',100) END AS reason
FROM public.risk_riskevent;
CREATE OR REPLACE VIEW replay.profile AS
SELECT replace(name,'ENTRY_QUALITY_PROFILE_','') AS name,params_json->'value' AS value
FROM public.signals_strategyconfig WHERE version='runtime_cfg_v1' AND enabled
AND name IN ('ENTRY_QUALITY_PROFILE_ENABLED','ENTRY_QUALITY_PROFILE_ALLOWED_SYMBOLS',
'ENTRY_QUALITY_PROFILE_ALLOWED_SESSIONS','ENTRY_QUALITY_PROFILE_ALLOWED_MODULE_SETS',
'ENTRY_QUALITY_PROFILE_MIN_NET_SCORE');
CREATE OR REPLACE VIEW replay.equity AS
SELECT equity_usdt AS equity FROM public.execution_balancesnapshot ORDER BY id DESC LIMIT 1;
GRANT USAGE ON SCHEMA replay TO replay_reader;
GRANT SELECT ON replay.signals,replay.orders,replay.blocks,replay.profile,replay.equity TO replay_reader;
ALTER ROLE replay_reader SET default_transaction_read_only = on;
ALTER ROLE replay_reader SET statement_timeout = '12s';
COMMIT;
