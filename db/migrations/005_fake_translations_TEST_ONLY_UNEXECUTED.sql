-- TEST ONLY — FAKE TRANSLATION ROWS — UNEXECUTED.
-- Run only in a disposable/test database after 001-003. Never run in production.
-- Uses one active account solely to satisfy translations.user_id NOT NULL.
-- No file path, webcam frame, image, or video is written.
-- To remove these rows later, delete translations where input_text starts with
-- '__AI_ACCURACY_TEST__'; prediction_feedback cascades with translation deletes.

SET @test_user_id = (SELECT MIN(user_id) FROM users WHERE status='active');
SELECT @test_user_id AS selected_test_user_id;

START TRANSACTION;

INSERT INTO translations
  (user_id, mode, input_type, input_file_path, input_text, predicted_text,
   result_type, confidence_score, model_id, latency_ms, source_type, created_at)
SELECT @test_user_id, 'sign_to_text', sample.input_type, NULL,
       CONCAT('__AI_ACCURACY_TEST__', sample.sample_key), sample.predicted_text,
       'test', sample.confidence_score, m.model_id, sample.latency_ms,
       sample.source_type, sample.created_at
FROM (
  SELECT 'alphabet_low' AS sample_key, 'photo' AS input_type, 'upload' AS source_type,
         'A' AS predicted_text, 18.00 AS confidence_score, 142 AS latency_ms,
         '2026-12-07 10:00:00' AS created_at, 'alphabet' AS model_key
  UNION ALL SELECT 'alphabet_mid','webcam','webcam','B',75.00,88,'2026-12-07 10:01:00','alphabet'
  UNION ALL SELECT 'alphabet_high','photo','upload','C',96.50,121,'2026-12-07 10:02:00','alphabet'
  UNION ALL SELECT 'number_low','numbers','practice','3',42.00,94,'2026-12-07 10:03:00','number'
  UNION ALL SELECT 'number_high','numbers','webcam','7',91.20,101,'2026-12-07 10:04:00','number'
  UNION ALL SELECT 'word_mid','words','practice','HELLO',68.30,512,'2026-12-07 10:05:00','word'
) AS sample
JOIN ai_models m ON m.model_key=sample.model_key
WHERE @test_user_id IS NOT NULL
  AND NOT EXISTS (
    SELECT 1 FROM translations old
    WHERE old.user_id=@test_user_id
      AND old.input_text=CONCAT('__AI_ACCURACY_TEST__', sample.sample_key)
      AND old.model_id=m.model_id
  );

-- This script is intentionally NOT committed or run by Codex. Review inserted
-- rows in the disposable DB, then COMMIT manually; otherwise issue ROLLBACK.
SELECT translation_id, input_type, confidence_score, model_id, source_type, created_at
FROM translations
WHERE input_text LIKE '__AI_ACCURACY_TEST__%'
ORDER BY created_at, translation_id;

-- COMMIT;
-- ROLLBACK;
