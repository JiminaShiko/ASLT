-- Normalized per-item predictions for history and admin details.
-- Safe to re-run. DDL is additive and MySQL/TiDB implicitly commits DDL.

CREATE TABLE IF NOT EXISTS translation_prediction_items (
  item_id INT NOT NULL AUTO_INCREMENT,
  translation_id INT NOT NULL,
  item_ordinal INT NOT NULL,
  predicted_label VARCHAR(100) NOT NULL,
  confidence_score DECIMAL(5,2) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (item_id),
  UNIQUE KEY uq_translation_prediction_item (translation_id,item_ordinal),
  KEY idx_prediction_item_label (predicted_label),
  CONSTRAINT fk_prediction_item_translation FOREIGN KEY (translation_id)
    REFERENCES translations (translation_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS translation_prediction_candidates (
  candidate_id INT NOT NULL AUTO_INCREMENT,
  item_id INT NOT NULL,
  candidate_ordinal TINYINT NOT NULL,
  candidate_label VARCHAR(100) NOT NULL,
  confidence_score DECIMAL(5,2) NOT NULL,
  PRIMARY KEY (candidate_id),
  UNIQUE KEY uq_prediction_candidate_ordinal (item_id,candidate_ordinal),
  CONSTRAINT fk_prediction_candidate_item FOREIGN KEY (item_id)
    REFERENCES translation_prediction_items (item_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- Add the link only if it does not already exist.
SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND COLUMN_NAME='translation_id');
SET @ddl=IF(@has_col=0,'ALTER TABLE search_history ADD COLUMN translation_id INT NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND INDEX_NAME='idx_search_history_translation');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_search_history_translation ON search_history(translation_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_fk=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS
 WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND CONSTRAINT_NAME='fk_search_history_translation');
SET @ddl=IF(@has_fk=0,'ALTER TABLE search_history ADD CONSTRAINT fk_search_history_translation FOREIGN KEY(translation_id) REFERENCES translations(translation_id) ON DELETE SET NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND COLUMN_NAME='model_id');
SET @ddl=IF(@has_col=0,'ALTER TABLE search_history ADD COLUMN model_id INT NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND INDEX_NAME='idx_search_history_model');
SET @ddl=IF(@has_index=0,'CREATE INDEX idx_search_history_model ON search_history(model_id)','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_fk=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS
 WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND CONSTRAINT_NAME='fk_search_history_model');
SET @ddl=IF(@has_fk=0,'ALTER TABLE search_history ADD CONSTRAINT fk_search_history_model FOREIGN KEY(model_id) REFERENCES ai_models(model_id) ON DELETE SET NULL','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
