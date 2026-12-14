-- Idempotent evaluation seed for the three model families (no version table).
START TRANSACTION;

INSERT INTO ai_models(model_key,display_name,input_type,is_active) VALUES
 ('alphabet','ASL letters (landmark)','landmark',1),
 ('number','ASL numbers (landmark)','landmark',1),
 ('word','ASL words (video)','video',1)
ON DUPLICATE KEY UPDATE display_name=VALUES(display_name),input_type=VALUES(input_type),is_active=1;

INSERT INTO eval_protocols(protocol_name)
VALUES ('leave-one-dataset-out'),('signer-disjoint test')
ON DUPLICATE KEY UPDATE protocol_name=VALUES(protocol_name);

INSERT INTO model_accuracy
 (model_name,model_version,eval_protocol,model_id,protocol_id,
  accuracy_percentage,correct_predictions,total_samples,evaluated_at)
SELECT m.display_name,'asl_all',p.protocol_name,m.model_id,p.protocol_id,
  68.70,85641,124663,'2026-11-21 11:18:27'
FROM ai_models m JOIN eval_protocols p
 ON p.protocol_name='leave-one-dataset-out'
WHERE m.model_key='alphabet'
AND NOT EXISTS (SELECT 1 FROM model_accuracy a
 WHERE a.model_id=m.model_id AND a.protocol_id=p.protocol_id
 AND a.evaluated_at='2026-11-21 11:18:27');

INSERT INTO model_accuracy
 (model_name,model_version,eval_protocol,model_id,protocol_id,
  accuracy_percentage,correct_predictions,total_samples,evaluated_at)
SELECT m.display_name,'asl_numbers',p.protocol_name,m.model_id,p.protocol_id,
  85.70,12003,14013,'2026-12-01 21:53:10'
FROM ai_models m JOIN eval_protocols p
 ON p.protocol_name='leave-one-dataset-out'
WHERE m.model_key='number'
AND NOT EXISTS (SELECT 1 FROM model_accuracy a
 WHERE a.model_id=m.model_id AND a.protocol_id=p.protocol_id
 AND a.evaluated_at='2026-12-01 21:53:10');

INSERT INTO model_accuracy
 (model_name,model_version,eval_protocol,model_id,protocol_id,
  accuracy_percentage,correct_predictions,total_samples,evaluated_at)
SELECT m.display_name,'commitable-v1',p.protocol_name,m.model_id,p.protocol_id,
  64.90,807,1243,CURRENT_TIMESTAMP
FROM ai_models m JOIN eval_protocols p
 ON p.protocol_name='signer-disjoint test'
WHERE m.model_key='word'
AND NOT EXISTS (SELECT 1 FROM model_accuracy a
 WHERE a.model_id=m.model_id AND a.protocol_id=p.protocol_id
 AND a.accuracy_percentage=64.90);

-- Word report test split: 807 correct of 1243 samples (reports/predictions.csv).
-- Older databases already have this row with NULL counts, so fill those in place.
UPDATE model_accuracy a
JOIN ai_models m ON m.model_id=a.model_id
JOIN eval_protocols p ON p.protocol_id=a.protocol_id
SET a.correct_predictions=807, a.total_samples=1243
WHERE m.model_key='word' AND p.protocol_name='signer-disjoint test'
AND a.accuracy_percentage=64.90
AND a.correct_predictions IS NULL AND a.total_samples IS NULL;

COMMIT;
