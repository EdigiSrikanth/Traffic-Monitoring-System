-- Phase 4: camera metadata + job state, event ids for acknowledgement.
ALTER TABLE cameras ADD COLUMN IF NOT EXISTS meta     jsonb DEFAULT '{}'::jsonb;  -- fps, size, duration, vfr
ALTER TABLE cameras ADD COLUMN IF NOT EXISTS last_run jsonb;                     -- summary of the latest run
ALTER TABLE cameras ADD COLUMN IF NOT EXISTS created_at timestamptz DEFAULT now();

CREATE SEQUENCE IF NOT EXISTS events_id_seq;
ALTER TABLE events ADD COLUMN IF NOT EXISTS id bigint DEFAULT nextval('events_id_seq');
CREATE INDEX IF NOT EXISTS events_id ON events (id);
