-- Run once in the approved PostgreSQL primary database as an administrator.
-- Create the dedicated LOGIN role and its password separately.
BEGIN;
CREATE SCHEMA IF NOT EXISTS e01_colab;
CREATE TABLE IF NOT EXISTS e01_colab.registry (
    key text PRIMARY KEY,
    state jsonb NOT NULL CHECK (jsonb_typeof(state) = 'object')
);
REVOKE ALL ON SCHEMA e01_colab FROM PUBLIC;
REVOKE ALL ON TABLE e01_colab.registry FROM PUBLIC;
GRANT USAGE ON SCHEMA e01_colab TO e01_worker;
GRANT SELECT, INSERT, UPDATE ON TABLE e01_colab.registry TO e01_worker;
COMMIT;
