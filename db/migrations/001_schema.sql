-- Signrest AI Accuracy & Logs: normalized schema WITHOUT model version tracking.
-- Back up first. MySQL/TiDB DDL implicitly commits; this file is not atomic.
-- Select the application database before running. Existing columns are retained.

SELECT TABLE_NAME, ENGINE, TABLE_COLLATION
FROM information_schema.TABLES
WHERE TABLE_SCHEMA=DATABASE()
  AND TABLE_NAME IN ('users','translations','model_accuracy');

SELECT DISTINCT mode, input_type FROM translations ORDER BY mode,input_type;
SELECT model_name, model_version FROM model_accuracy ORDER BY model_name,model_version;
SELECT MIN(confidence_score), MAX(confidence_score) FROM translations;
SELECT COUNT(*) FROM translations WHERE user_id IS NULL;

CREATE TABLE IF NOT EXISTS ai_models (
  model_id INT NOT NULL AUTO_INCREMENT,
  model_key VARCHAR(30) NOT NULL,
  display_name VARCHAR(100) NOT NULL,
  input_type ENUM('landmark','video') NOT NULL,
  is_active TINYINT(1) NOT NULL DEFAULT 1,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY(model_id), UNIQUE KEY uq_ai_models_key(model_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS eval_protocols (
  protocol_id INT NOT NULL AUTO_INCREMENT,
  protocol_name VARCHAR(100) NOT NULL,
  PRIMARY KEY(protocol_id), UNIQUE KEY uq_eval_protocols_name(protocol_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- Compatibility text for existing readers; protocol_id is authoritative.
SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND COLUMN_NAME='eval_protocol');
SET @ddl=IF(@has_col=0,'ALTER TABLE model_accuracy ADD COLUMN eval_protocol VARCHAR(100) NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND COLUMN_NAME='model_id');
SET @ddl=IF(@has_col=0,'ALTER TABLE model_accuracy ADD COLUMN model_id INT NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND COLUMN_NAME='protocol_id');
SET @ddl=IF(@has_col=0,'ALTER TABLE model_accuracy ADD COLUMN protocol_id INT NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND INDEX_NAME='idx_model_accuracy_model');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_model_accuracy_model ON model_accuracy(model_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND INDEX_NAME='idx_model_accuracy_protocol');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_model_accuracy_protocol ON model_accuracy(protocol_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND CONSTRAINT_NAME='fk_model_accuracy_model');
SET @ddl=IF(@has_constraint=0,'ALTER TABLE model_accuracy ADD CONSTRAINT fk_model_accuracy_model FOREIGN KEY(model_id) REFERENCES ai_models(model_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND CONSTRAINT_NAME='fk_model_accuracy_protocol');
SET @ddl=IF(@has_constraint=0,'ALTER TABLE model_accuracy ADD CONSTRAINT fk_model_accuracy_protocol FOREIGN KEY(protocol_id) REFERENCES eval_protocols(protocol_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND INDEX_NAME='uq_model_accuracy_model_protocol');
SET @ddl=IF(@has_index=0,'ALTER TABLE model_accuracy ADD CONSTRAINT uq_model_accuracy_model_protocol UNIQUE(model_id,protocol_id,evaluated_at)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND CONSTRAINT_NAME='ck_model_accuracy_counts');
SET @ddl=IF(@has_constraint=0,'ALTER TABLE model_accuracy ADD CONSTRAINT ck_model_accuracy_counts CHECK(correct_predictions IS NULL OR total_samples IS NULL OR correct_predictions<=total_samples)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND CONSTRAINT_NAME='ck_model_accuracy_percentage');
SET @ddl=IF(@has_constraint=0,'ALTER TABLE model_accuracy ADD CONSTRAINT ck_model_accuracy_percentage CHECK(accuracy_percentage IS NULL OR accuracy_percentage BETWEEN 0 AND 100)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND COLUMN_NAME='model_id');
SET @ddl=IF(@has_col=0,'ALTER TABLE translations ADD COLUMN model_id INT NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND COLUMN_NAME='latency_ms');
SET @ddl=IF(@has_col=0,'ALTER TABLE translations ADD COLUMN latency_ms INT NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND COLUMN_NAME='source_type');
SET @ddl=IF(@has_col=0,'ALTER TABLE translations ADD COLUMN source_type ENUM(''webcam'',''upload'',''practice'') NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND INDEX_NAME='idx_translations_model');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_translations_model ON translations(model_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND INDEX_NAME='idx_translations_created_at');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_translations_created_at ON translations(created_at)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND INDEX_NAME='idx_translations_confidence');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_translations_confidence ON translations(confidence_score)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND INDEX_NAME='idx_translations_user_created');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_translations_user_created ON translations(user_id,created_at)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND CONSTRAINT_NAME='fk_translations_model');
SET @ddl=IF(@has_constraint=0,'ALTER TABLE translations ADD CONSTRAINT fk_translations_model FOREIGN KEY(model_id) REFERENCES ai_models(model_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND CONSTRAINT_NAME='ck_translations_confidence');
SET @ddl=IF(@has_constraint=0,'ALTER TABLE translations ADD CONSTRAINT ck_translations_confidence CHECK(confidence_score IS NULL OR confidence_score BETWEEN 0 AND 100)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

CREATE TABLE IF NOT EXISTS prediction_feedback (
  feedback_id INT NOT NULL AUTO_INCREMENT,
  translation_id INT NOT NULL,
  actual_label VARCHAR(100) NOT NULL,
  is_correct TINYINT(1) NOT NULL,
  source ENUM('user','admin') NOT NULL,
  reviewed_by INT NULL,
  notes VARCHAR(255) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY(feedback_id),
  KEY idx_prediction_feedback_translation(translation_id),
  KEY idx_prediction_feedback_reviewer(reviewed_by),
  CONSTRAINT fk_prediction_feedback_translation FOREIGN KEY(translation_id)
    REFERENCES translations(translation_id) ON DELETE CASCADE,
  CONSTRAINT fk_prediction_feedback_reviewer FOREIGN KEY(reviewed_by)
    REFERENCES users(user_id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

SELECT TABLE_NAME, ENGINE, TABLE_COLLATION
FROM information_schema.TABLES
WHERE TABLE_SCHEMA=DATABASE()
  AND TABLE_NAME IN ('users','translations','model_accuracy','ai_models',
                     'eval_protocols','prediction_feedback');
