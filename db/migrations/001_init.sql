-- Traffic AI schema (spec section 14) + line_1m (line-level LOS/headway/congestion),
-- zone extras (max_occ, queue_max_m), flow_1h and zone_15m continuous aggregates.
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS cameras (
  id            text PRIMARY KEY,
  name          text NOT NULL,
  source_uri    text NOT NULL,
  config        jsonb NOT NULL,          -- lines, zones, calibration, thresholds
  status        text DEFAULT 'stopped',
  updated_at    timestamptz DEFAULT now()
);

-- one row per line crossing
CREATE TABLE IF NOT EXISTS crossings (
  ts         timestamptz NOT NULL,
  camera_id  text NOT NULL REFERENCES cameras(id),
  line_id    text NOT NULL,
  track_id   bigint NOT NULL,
  cls        text NOT NULL,
  direction  text NOT NULL,              -- in | out
  speed_kmh  real
);
SELECT create_hypertable('crossings', 'ts', chunk_time_interval => interval '1 day', if_not_exists => true);
CREATE INDEX IF NOT EXISTS crossings_cam_ts ON crossings (camera_id, ts DESC);

-- one row per finished track
CREATE TABLE IF NOT EXISTS vehicles (
  end_ts        timestamptz NOT NULL,
  camera_id     text NOT NULL,
  track_id      bigint NOT NULL,
  cls           text NOT NULL,
  median_kmh    real,
  max_kmh       real,                    -- p95 of live speed (robust "max")
  origin_zone   text,
  dest_zone     text,
  duration_s    real
);
SELECT create_hypertable('vehicles', 'end_ts', if_not_exists => true);
CREATE INDEX IF NOT EXISTS vehicles_cam_ts ON vehicles (camera_id, end_ts DESC);

-- 1-minute bins per class, written by the worker
CREATE TABLE IF NOT EXISTS flow_1m (
  bucket     timestamptz NOT NULL,
  camera_id  text NOT NULL,
  line_id    text NOT NULL,
  direction  text NOT NULL,
  cls        text NOT NULL,
  volume     int NOT NULL,
  pcu        real NOT NULL,
  tms_kmh    real,
  sms_kmh    real,
  p85_kmh    real,
  PRIMARY KEY (camera_id, line_id, direction, cls, bucket)
);
SELECT create_hypertable('flow_1m', 'bucket', if_not_exists => true);

-- 1-minute bins per line + direction (all classes)
CREATE TABLE IF NOT EXISTS line_1m (
  bucket            timestamptz NOT NULL,
  camera_id         text NOT NULL,
  line_id           text NOT NULL,
  direction         text NOT NULL,
  volume            int NOT NULL,
  pcu               real NOT NULL,
  flow_vph          real,
  pcu_vph           real,
  sms_kmh           real,
  p85_kmh           real,
  mean_headway_s    real,
  vc_ratio          real,
  los               text,
  congestion_index  real,
  PRIMARY KEY (camera_id, line_id, direction, bucket)
);
SELECT create_hypertable('line_1m', 'bucket', if_not_exists => true);

CREATE TABLE IF NOT EXISTS zone_1m (
  bucket        timestamptz NOT NULL,
  camera_id     text NOT NULL,
  zone_id       text NOT NULL,
  mean_occ      real,
  max_occ       int,
  density_vpkm  real,
  queue_m       real,
  queue_max_m   real,
  PRIMARY KEY (camera_id, zone_id, bucket)
);
SELECT create_hypertable('zone_1m', 'bucket', if_not_exists => true);

CREATE TABLE IF NOT EXISTS events (
  ts           timestamptz NOT NULL,
  camera_id    text NOT NULL,
  type         text NOT NULL,   -- overspeed | wrong_way | stopped | congestion | pedestrian_on_carriageway | daynight | health
  track_id     bigint,
  severity     text,
  payload      jsonb,           -- speed, class, snapshot path, etc.
  acknowledged boolean DEFAULT false
);
SELECT create_hypertable('events', 'ts', if_not_exists => true);
CREATE INDEX IF NOT EXISTS events_cam_ts ON events (camera_id, ts DESC);

-- 15-minute rollup (refreshed automatically)
CREATE MATERIALIZED VIEW IF NOT EXISTS flow_15m WITH (timescaledb.continuous) AS
SELECT time_bucket('15 minutes', bucket) AS bucket, camera_id, line_id, direction, cls,
       sum(volume) AS volume, sum(pcu) AS pcu,
       sum(tms_kmh * volume) / NULLIF(sum(volume) FILTER (WHERE tms_kmh IS NOT NULL), 0) AS tms_kmh
FROM flow_1m GROUP BY 1, 2, 3, 4, 5
WITH NO DATA;
SELECT add_continuous_aggregate_policy('flow_15m',
  start_offset => interval '2 hours', end_offset => interval '1 minute',
  schedule_interval => interval '5 minutes', if_not_exists => true);

-- hourly, hierarchical on flow_15m
CREATE MATERIALIZED VIEW IF NOT EXISTS flow_1h WITH (timescaledb.continuous) AS
SELECT time_bucket('1 hour', bucket) AS bucket, camera_id, line_id, direction, cls,
       sum(volume) AS volume, sum(pcu) AS pcu,
       sum(tms_kmh * volume) / NULLIF(sum(volume) FILTER (WHERE tms_kmh IS NOT NULL), 0) AS tms_kmh
FROM flow_15m GROUP BY 1, 2, 3, 4, 5
WITH NO DATA;
SELECT add_continuous_aggregate_policy('flow_1h',
  start_offset => interval '6 hours', end_offset => interval '15 minutes',
  schedule_interval => interval '15 minutes', if_not_exists => true);

CREATE MATERIALIZED VIEW IF NOT EXISTS zone_15m WITH (timescaledb.continuous) AS
SELECT time_bucket('15 minutes', bucket) AS bucket, camera_id, zone_id,
       avg(mean_occ) AS mean_occ, max(max_occ) AS max_occ, avg(density_vpkm) AS density_vpkm,
       avg(queue_m) AS queue_m, max(queue_max_m) AS queue_max_m
FROM zone_1m GROUP BY 1, 2, 3
WITH NO DATA;
SELECT add_continuous_aggregate_policy('zone_15m',
  start_offset => interval '2 hours', end_offset => interval '1 minute',
  schedule_interval => interval '5 minutes', if_not_exists => true);

SELECT add_retention_policy('crossings', interval '90 days', if_not_exists => true);
SELECT add_retention_policy('vehicles',  interval '90 days', if_not_exists => true);
