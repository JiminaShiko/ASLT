-- Rollback for 004_cleanup_OPTIONAL.sql only.
-- Restores deprecated text values from ai_accuracy_legacy_columns_backup.
-- Run against the same database; retain the backup table until restoration is done.

SET @has_col = (SELECT COUNT(*) FROM information_schema.COLUMNS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND COLUMN_NAME='model_name');
SET @ddl = IF(@has_col=0, 'ALTER TABLE model_accuracy ADD COLUMN model_name VARCHAR(150) NULL', 'DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

SET @has_col = (SELECT COUNT(*) FROM information_schema.COLUMNS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND COLUMN_NAME='model_version');
SET @ddl = IF(@has_col=0, 'ALTER TABLE model_accuracy ADD COLUMN model_version VARCHAR(50) NULL', 'DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

UPDATE model_accuracy a
LEFT JOIN ai_accuracy_legacy_columns_backup b ON b.accuracy_id=a.accuracy_id
SET a.model_name=COALESCE(b.model_name, 'Unmapped evaluation'),
    a.model_version=b.model_version
WHERE a.model_name IS NULL;

ALTER TABLE model_accuracy MODIFY COLUMN model_name VARCHAR(150) NOT NULL;
ALTER TABLE model_accuracy
  MODIFY COLUMN model_id INT NULL,
  MODIFY COLUMN protocol_id INT NULL;

SET @has_index = (SELECT COUNT(*) FROM information_schema.STATISTICS
 WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND INDEX_NAME='uq_model_accuracy_eval');
SET @ddl = IF(@has_index=0, 'CREATE UNIQUE INDEX uq_model_accuracy_eval ON model_accuracy(model_name,model_version,eval_protocol,evaluated_at)', 'DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

-- Keep ai_accuracy_legacy_columns_backup until you have confirmed the restored values.
