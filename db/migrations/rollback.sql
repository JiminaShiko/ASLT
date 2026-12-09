-- Manual rollback for the no-version 001-003 migrations.
-- Stop the app and back up first. Deletes prediction_feedback and migration seeds.
START TRANSACTION;

DELETE a FROM model_accuracy a
JOIN ai_models m ON m.model_id=a.model_id
JOIN eval_protocols p ON p.protocol_id=a.protocol_id
WHERE (m.model_key='alphabet' AND p.protocol_name='leave-one-dataset-out'
       AND a.evaluated_at='2026-11-21 11:18:27' AND a.accuracy_percentage=68.70)
   OR (m.model_key='number' AND p.protocol_name='leave-one-dataset-out'
       AND a.evaluated_at='2026-12-01 21:53:10' AND a.accuracy_percentage=85.70)
   OR (m.model_key='word' AND p.protocol_name='signer-disjoint test'
       AND a.accuracy_percentage=64.90 AND a.correct_predictions IS NULL
       AND a.total_samples IS NULL);

DELETE FROM translations WHERE input_text LIKE '__AI_ACCURACY_TEST__%';
UPDATE translations SET model_id=NULL WHERE model_id IS NOT NULL;
UPDATE model_accuracy SET model_id=NULL,protocol_id=NULL
WHERE model_id IS NOT NULL OR protocol_id IS NOT NULL;
COMMIT;

SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='translations' AND CONSTRAINT_NAME='fk_translations_model');
SET @ddl=IF(@has_constraint>0,'ALTER TABLE translations DROP FOREIGN KEY fk_translations_model','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND CONSTRAINT_NAME='fk_model_accuracy_model');
SET @ddl=IF(@has_constraint>0,'ALTER TABLE model_accuracy DROP FOREIGN KEY fk_model_accuracy_model','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND CONSTRAINT_NAME='fk_model_accuracy_protocol');
SET @ddl=IF(@has_constraint>0,'ALTER TABLE model_accuracy DROP FOREIGN KEY fk_model_accuracy_protocol','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='model_accuracy' AND INDEX_NAME='uq_model_accuracy_model_protocol');
SET @ddl=IF(@has_index>0,'ALTER TABLE model_accuracy DROP INDEX uq_model_accuracy_model_protocol','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

-- Remove the normalized per-prediction and per-class tables added by 004/005.
DROP TABLE IF EXISTS translation_prediction_candidates;
DROP TABLE IF EXISTS translation_prediction_items;
DROP TABLE IF EXISTS model_class_accuracies;

-- Remove the optional links added to search_history by 004.
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND CONSTRAINT_NAME='fk_search_history_translation');
SET @ddl=IF(@has_constraint>0,'ALTER TABLE search_history DROP FOREIGN KEY fk_search_history_translation','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_constraint=(SELECT COUNT(*) FROM information_schema.TABLE_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND CONSTRAINT_NAME='fk_search_history_model');
SET @ddl=IF(@has_constraint>0,'ALTER TABLE search_history DROP FOREIGN KEY fk_search_history_model','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND INDEX_NAME='idx_search_history_translation');
SET @ddl=IF(@has_index>0,'ALTER TABLE search_history DROP INDEX idx_search_history_translation','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_index=(SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND INDEX_NAME='idx_search_history_model');
SET @ddl=IF(@has_index>0,'ALTER TABLE search_history DROP INDEX idx_search_history_model','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND COLUMN_NAME='translation_id');
SET @ddl=IF(@has_col>0,'ALTER TABLE search_history DROP COLUMN translation_id','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;
SET @has_col=(SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='search_history' AND COLUMN_NAME='model_id');
SET @ddl=IF(@has_col>0,'ALTER TABLE search_history DROP COLUMN model_id','DO 0');
PREPARE ai_ddl FROM @ddl; EXECUTE ai_ddl; DEALLOCATE PREPARE ai_ddl;

DROP TABLE IF EXISTS prediction_feedback;
DROP TABLE IF EXISTS eval_protocols;
DROP TABLE IF EXISTS ai_models;

-- Remove only new columns after confirming their names did not predate migration.
ALTER TABLE translations DROP COLUMN model_id, DROP COLUMN source_type;
ALTER TABLE model_accuracy DROP COLUMN model_id, DROP COLUMN protocol_id;
