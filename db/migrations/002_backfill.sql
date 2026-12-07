-- Idempotent data backfill for the three model families (no version table).
-- Run after 001_schema.sql in the selected application database.
START TRANSACTION;

INSERT INTO ai_models(model_key,display_name,input_type,is_active) VALUES
 ('alphabet','ASL letters (landmark)','landmark',1),
 ('number','ASL numbers (landmark)','landmark',1),
 ('word','ASL words (video)','video',1)
ON DUPLICATE KEY UPDATE display_name=VALUES(display_name),input_type=VALUES(input_type),is_active=1;

INSERT INTO eval_protocols(protocol_name)
VALUES ('leave-one-dataset-out'),('signer-disjoint test')
ON DUPLICATE KEY UPDATE protocol_name=VALUES(protocol_name);

-- Link evaluations by existing model_name and protocol text. If the protocol
-- was embedded in model_version, use the suffix after the model tag.
UPDATE model_accuracy a
JOIN ai_models m ON m.display_name=a.model_name
JOIN eval_protocols p ON p.protocol_name=COALESCE(
 NULLIF(a.eval_protocol,''),
 CASE
  WHEN a.model_name='ASL letters (landmark)' AND a.model_version LIKE 'asl_all - %'
    THEN SUBSTRING(a.model_version,CHAR_LENGTH('asl_all')+4)
  WHEN a.model_name='ASL numbers (landmark)' AND a.model_version LIKE 'asl_numbers - %'
    THEN SUBSTRING(a.model_version,CHAR_LENGTH('asl_numbers')+4)
  WHEN a.model_name='ASL words (video)' AND a.model_version LIKE 'commitable-v1 - %'
    THEN SUBSTRING(a.model_version,CHAR_LENGTH('commitable-v1')+4)
  ELSE NULL
 END)
SET a.model_id=m.model_id,a.protocol_id=p.protocol_id
WHERE a.model_id IS NULL OR a.protocol_id IS NULL;

-- In this app mode is direction; input_type identifies the model family.
UPDATE translations t
JOIN ai_models m ON m.model_key=CASE
 WHEN LOWER(TRIM(t.mode))='alphabet' THEN 'alphabet'
 WHEN LOWER(TRIM(t.mode))='number' THEN 'number'
 WHEN LOWER(TRIM(t.mode))='word' THEN 'word'
 WHEN LOWER(TRIM(t.mode)) IN ('sign_to_text','sign to text')
      AND LOWER(TRIM(t.input_type)) IN ('photo','webcam','upload') THEN 'alphabet'
 WHEN LOWER(TRIM(t.mode)) IN ('sign_to_text','sign to text')
      AND LOWER(TRIM(t.input_type)) IN ('number','numbers') THEN 'number'
 WHEN LOWER(TRIM(t.mode)) IN ('sign_to_text','sign to text')
      AND LOWER(TRIM(t.input_type)) IN ('word','words') THEN 'word'
 ELSE NULL END
SET t.model_id=m.model_id
WHERE t.model_id IS NULL;

UPDATE translations
SET source_type=CASE LOWER(TRIM(input_type))
 WHEN 'webcam' THEN 'webcam'
 WHEN 'photo' THEN 'upload'
 WHEN 'upload' THEN 'upload'
 ELSE source_type END
WHERE source_type IS NULL
  AND LOWER(TRIM(input_type)) IN ('webcam','photo','upload');

COMMIT;

-- Review unmatched accuracy and expected unlinked non-model translations.
SELECT accuracy_id,model_name,model_version,eval_protocol,model_id,protocol_id
FROM model_accuracy WHERE model_id IS NULL OR protocol_id IS NULL;
SELECT mode,input_type,COUNT(*) AS rows_without_model
FROM translations WHERE model_id IS NULL GROUP BY mode,input_type;
