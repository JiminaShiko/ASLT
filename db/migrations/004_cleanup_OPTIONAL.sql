-- OPTIONAL CLEANUP ONLY. Do not run until the admin page, logging, backfill,
-- and verification queries have all been confirmed against the live database.
-- 001-003 deliberately retain the legacy model_accuracy text columns.
-- translations.mode is still used by app code and must remain.

-- Preconditions: both normalized links must be complete and the new API must
-- no longer read model_name/model_version. Review all output before proceeding.
SELECT COUNT(*) AS evaluations_missing_links
FROM model_accuracy WHERE model_id IS NULL OR protocol_id IS NULL;
SET @cleanup_ready = (SELECT COUNT(*)=0 FROM model_accuracy
                     WHERE model_id IS NULL OR protocol_id IS NULL);

SELECT TABLE_NAME, INDEX_NAME,
       GROUP_CONCAT(COLUMN_NAME ORDER BY SEQ_IN_INDEX) AS indexed_columns
FROM information_schema.STATISTICS
WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy'
GROUP BY TABLE_NAME, INDEX_NAME
ORDER BY INDEX_NAME;

-- Preserve the deprecated values so the optional cleanup can be reversed.
CREATE TABLE IF NOT EXISTS ai_accuracy_legacy_columns_backup (
  accuracy_id INT NOT NULL,
  model_name VARCHAR(150) NULL,
  model_version VARCHAR(50) NULL,
  backed_up_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (accuracy_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

INSERT INTO ai_accuracy_legacy_columns_backup (accuracy_id, model_name, model_version)
SELECT accuracy_id, model_name, model_version
FROM model_accuracy
ON DUPLICATE KEY UPDATE
  model_name=VALUES(model_name), model_version=VALUES(model_version);

-- Drop the older unique key if it blocks dropping the legacy columns.
SET @has_index = (SELECT COUNT(*) FROM information_schema.STATISTICS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy'
   AND INDEX_NAME='uq_model_accuracy_eval');
SET @ddl = IF(@cleanup_ready=1 AND @has_index>0,
              'DROP INDEX uq_model_accuracy_eval ON model_accuracy', 'DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

-- Abort naturally if these checks return non-zero / NULL; only run after manual
-- review confirms all rows can be linked and no other index depends on columns.
SET @ddl = IF(@cleanup_ready=1,
  'ALTER TABLE model_accuracy MODIFY COLUMN model_id INT NOT NULL, MODIFY COLUMN protocol_id INT NOT NULL',
  'DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_col = (SELECT COUNT(*) FROM information_schema.COLUMNS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND COLUMN_NAME='model_name');
SET @ddl = IF(@cleanup_ready=1 AND @has_col>0, 'ALTER TABLE model_accuracy DROP COLUMN model_name', 'DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_col = (SELECT COUNT(*) FROM information_schema.COLUMNS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND COLUMN_NAME='model_version');
SET @ddl = IF(@cleanup_ready=1 AND @has_col>0, 'ALTER TABLE model_accuracy DROP COLUMN model_version', 'DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

-- Keep translations.mode: overview and other existing endpoints still use it.
-- Keep the backup table until the cleanup has been accepted and rollback is no
-- longer needed. This file has not been run.
