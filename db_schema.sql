CREATE TABLE IF NOT EXISTS pending_uploads (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dedup_key TEXT,
  payload_json TEXT,
  image_path TEXT,
  tries INTEGER DEFAULT 0,
  last_try TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pending_dedup on pending_uploads(dedup_key);
```
