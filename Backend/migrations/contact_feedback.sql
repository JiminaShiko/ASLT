-- Run once on the existing Signrest database before enabling Contact Us.
ALTER TABLE feedbacks
  MODIFY COLUMN rating_score INT NULL,
  ADD COLUMN subject VARCHAR(150) NULL,
  ADD COLUMN attachment_names JSON NULL,
  ADD COLUMN contact_token CHAR(36) NULL,
  ADD UNIQUE KEY uq_feedback_contact_token (user_id, contact_token);
