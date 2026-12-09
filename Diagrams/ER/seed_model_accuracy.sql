-- Model evaluations shown on the admin "AI Accuracy & Logs" page.
-- Numbers come from the reports shipped with each model; every one is an
-- offline cross-dataset / signer-disjoint evaluation, not live webcam accuracy:
--   Model/asl_landmark_app/reports/report_all.md      68.7% (85,641/124,663 images)
--   Model/numberModel/reports/report_numbers.md        85.7% (12,003/14,013 images)
--   Model/videoModel/REPORT_WORDS.md                   64.9% (signer-disjoint test top-1)
--
-- model_version is the registry version_tag (Backend/config/ai_models.py) and
-- eval_protocol is how the number was measured. Safe to re-run: a row is only
-- added when that model/version/protocol has none yet, and history is never
-- overwritten (a new evaluation is a new row with a new evaluated_at).
--
-- The words evaluation has no sample counts and no measured date, so it uses a
-- fixed seed timestamp; the unique key needs a non-NULL value to stay idempotent.

INSERT INTO model_accuracy
  (model_name, model_version, eval_protocol, total_samples, correct_predictions,
   accuracy_percentage, evaluated_at)
SELECT * FROM (
  SELECT 'ASL letters (landmark)' AS model_name,
         'asl_all' AS model_version,
         'leave-one-dataset-out' AS eval_protocol,
         124663 AS total_samples,
         85641 AS correct_predictions,
         68.70 AS accuracy_percentage,
         '2026-11-21 11:18:27' AS evaluated_at
) AS seed
WHERE NOT EXISTS (
  SELECT 1 FROM model_accuracy
  WHERE model_name = seed.model_name
    AND model_version = seed.model_version
    AND eval_protocol = seed.eval_protocol
);

INSERT INTO model_accuracy
  (model_name, model_version, eval_protocol, total_samples, correct_predictions,
   accuracy_percentage, evaluated_at)
SELECT * FROM (
  SELECT 'ASL numbers (landmark)' AS model_name,
         'asl_numbers' AS model_version,
         'leave-one-dataset-out' AS eval_protocol,
         14013 AS total_samples,
         12003 AS correct_predictions,
         85.70 AS accuracy_percentage,
         '2026-12-01 21:53:10' AS evaluated_at
) AS seed
WHERE NOT EXISTS (
  SELECT 1 FROM model_accuracy
  WHERE model_name = seed.model_name
    AND model_version = seed.model_version
    AND eval_protocol = seed.eval_protocol
);

INSERT INTO model_accuracy
  (model_name, model_version, eval_protocol, total_samples, correct_predictions,
   accuracy_percentage, evaluated_at)
SELECT * FROM (
  SELECT 'ASL words (video)' AS model_name,
         'commitable-v1' AS model_version,
         'signer-disjoint test' AS eval_protocol,
         NULL AS total_samples,
         NULL AS correct_predictions,
         64.90 AS accuracy_percentage,
         '2026-12-07 09:00:00' AS evaluated_at
) AS seed
WHERE NOT EXISTS (
  SELECT 1 FROM model_accuracy
  WHERE model_name = seed.model_name
    AND model_version = seed.model_version
    AND eval_protocol = seed.eval_protocol
);
