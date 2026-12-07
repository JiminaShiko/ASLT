-- AI Accuracy & Logs: additive schema for the admin page.
-- Apply once (or let Backend/admin/accuracy.ensure_ai_logging_schema() apply it
-- at startup, which checks first). Nothing here drops or renames a column.
--
-- Written for MySQL 8.0 / MariaDB: re-running the file reports "duplicate
-- column" errors instead of changing anything, so prefer the startup hook.

USE aslt;

-- ---------------------------------------------------------------------------
-- model_accuracy: the protocol belongs beside the numbers it produced.
-- ---------------------------------------------------------------------------
ALTER TABLE model_accuracy
  ADD COLUMN eval_protocol VARCHAR(100) NULL AFTER accuracy_percentage;

-- Seeding is idempotent: one row per (model, version, protocol, time).
-- Keep history: a new evaluation is a new row, never an overwrite.
ALTER TABLE model_accuracy
  ADD UNIQUE KEY uq_model_accuracy_eval
      (model_name, model_version, eval_protocol, evaluated_at);

-- ---------------------------------------------------------------------------
-- translations: what the log needs and the table did not have.
-- user_id stays NOT NULL (guests are not logged).
-- ---------------------------------------------------------------------------
ALTER TABLE translations
  ADD COLUMN model_version VARCHAR(50) NULL AFTER confidence_score,
  ADD COLUMN latency_ms INT NULL AFTER model_version;

CREATE INDEX idx_translations_created_at ON translations (created_at);
CREATE INDEX idx_translations_mode ON translations (mode);
CREATE INDEX idx_translations_confidence ON translations (confidence_score);

-- ---------------------------------------------------------------------------
-- prediction_feedback: an admin (or later a user) correcting one prediction.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS prediction_feedback (
  feedback_id INT AUTO_INCREMENT PRIMARY KEY,
  translation_id INT NOT NULL,
  actual_label VARCHAR(100) NOT NULL,
  is_correct TINYINT(1) NOT NULL,
  source ENUM('user', 'admin') NOT NULL,
  reviewed_by INT NULL,
  notes VARCHAR(255) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_prediction_feedback_translation (translation_id),
  INDEX idx_prediction_feedback_reviewer (reviewed_by),
  CONSTRAINT fk_prediction_feedback_translation
    FOREIGN KEY (translation_id) REFERENCES translations (translation_id)
    ON DELETE CASCADE,
  CONSTRAINT fk_prediction_feedback_reviewer
    FOREIGN KEY (reviewed_by) REFERENCES users (user_id)
    ON DELETE SET NULL
);

-- ---------------------------------------------------------------------------
-- Legacy evaluation rows stored the protocol inside model_version
-- ("asl_all - leave-one-dataset-out"). Split them once; the seed then finds
-- them and does not insert duplicates.
-- ---------------------------------------------------------------------------
UPDATE model_accuracy
SET model_version = 'asl_all',
    eval_protocol = 'leave-one-dataset-out'
WHERE model_version = 'asl_all - leave-one-dataset-out';

UPDATE model_accuracy
SET model_version = 'asl_numbers',
    eval_protocol = 'leave-one-dataset-out'
WHERE model_version = 'asl_numbers - leave-one-dataset-out';

UPDATE model_accuracy
SET model_version = 'commitable-v1',
    eval_protocol = 'signer-disjoint test'
WHERE model_version = 'commitable-v1 - signer-disjoint test';
