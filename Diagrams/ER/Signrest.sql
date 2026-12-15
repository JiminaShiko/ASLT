CREATE TABLE `account_activity_log` (
  `activity_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `admin_id` int,
  `activity_type` varchar(30) NOT NULL,
  `description` varchar(255),
  `created_at` datetime NOT NULL
);

CREATE TABLE `ai_models` (
  `model_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `model_key` varchar(30) NOT NULL,
  `display_name` varchar(100) NOT NULL,
  `input_type` ENUM ('landmark', 'video') NOT NULL,
  `is_active` tinyint(1) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL DEFAULT (CURRENT_TIMESTAMP)
);

CREATE TABLE `cursor_default_settings` (
  `settings_id` tinyint PRIMARY KEY NOT NULL,
  `effect_id` int NOT NULL
);

CREATE TABLE `cursor_effect_selections` (
  `user_id` int NOT NULL,
  `effect_id` int NOT NULL,
  PRIMARY KEY (`user_id`, `effect_id`)
);

CREATE TABLE `cursor_effects` (
  `effect_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `effect_name` varchar(100) NOT NULL,
  `effect_path` varchar(500),
  `effect_type` varchar(20) NOT NULL DEFAULT 'both',
  `created_by_user_id` int,
  `status` varchar(20) DEFAULT 'active',
  `created_at` datetime,
  `pointer_alignment` json
);

CREATE TABLE `donations` (
  `donation_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `voucher_no` varchar(32),
  `user_id` int NOT NULL,
  `payment_method` ENUM ('stripe', 'mm_qr') NOT NULL,
  `mm_provider` varchar(40),
  `amount` decimal(12,2) NOT NULL,
  `currency` varchar(10) NOT NULL DEFAULT 'USD',
  `amount_usd_equiv` decimal(12,2) NOT NULL,
  `transaction_ref` varchar(255),
  `receipt_image` varchar(500),
  `donor_note` varchar(255),
  `status` ENUM ('pending', 'confirmed', 'rejected', 'awaiting_evidence', 'evidence_received') NOT NULL DEFAULT 'pending',
  `reviewed_by` int,
  `review_note` varchar(255),
  `created_at` datetime NOT NULL,
  `confirmed_at` datetime,
  `evidence_request_reason` varchar(500),
  `evidence_requested_by` int,
  `evidence_requested_at` datetime,
  `evidence_note` text,
  `evidence_submitted_at` datetime,
  `reviewed_at` datetime,
  `evidence_files` json,
  `message` varchar(255)
);

CREATE TABLE `eval_protocols` (
  `protocol_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `protocol_name` varchar(100) NOT NULL
);

CREATE TABLE `feedbacks` (
  `feedback_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `kind` varchar(16) NOT NULL DEFAULT 'feedback',
  `message` text,
  `rating_score` int,
  `status` varchar(20) DEFAULT 'pending',
  `admin_reply` text,
  `replied_by_user_id` int,
  `created_at` datetime,
  `updated_at` datetime,
  `subject` varchar(150),
  `attachment_names` json,
  `contact_token` char(36)
);

CREATE TABLE `login_history` (
  `login_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `login_time` datetime,
  `login_status` varchar(20) NOT NULL,
  `device_info` varchar(255),
  `ip_address` varchar(45)
);

CREATE TABLE `model_accuracy` (
  `accuracy_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `model_version` varchar(50),
  `total_samples` int,
  `correct_predictions` int,
  `accuracy_percentage` decimal(5,2),
  `evaluated_at` datetime,
  `model_id` int,
  `protocol_id` int
);

CREATE TABLE `model_class_accuracies` (
  `class_accuracy_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `model_id` int NOT NULL,
  `protocol_id` int NOT NULL,
  `class_label` varchar(100) NOT NULL,
  `total_samples` int NOT NULL,
  `correct_predictions` int NOT NULL,
  `accuracy_percentage` decimal(5,2) NOT NULL,
  `evaluated_at` datetime NOT NULL
);

CREATE TABLE `notifications` (
  `notification_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `recipient_id` int NOT NULL,
  `type` varchar(40) NOT NULL,
  `title` varchar(150) NOT NULL,
  `message` text NOT NULL,
  `reference_id` int,
  `has_voucher` tinyint(1) NOT NULL DEFAULT '0',
  `is_read` tinyint(1) NOT NULL DEFAULT '0',
  `created_at` datetime NOT NULL
);

CREATE TABLE `otp` (
  `otp_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `otp_code` varchar(10) NOT NULL,
  `purpose` varchar(30) NOT NULL,
  `expires_at` datetime NOT NULL,
  `is_verified` tinyint(1) DEFAULT '0',
  `created_at` datetime
);

CREATE TABLE `profile_border_effects` (
  `effect_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `name` varchar(100) NOT NULL,
  `preview_url` varchar(2048) NOT NULL,
  `stickers` json NOT NULL
);

CREATE TABLE `profile_border_stickers` (
  `asset_key` binary(32) PRIMARY KEY NOT NULL,
  `name` varchar(100) NOT NULL,
  `image_url` varchar(2048) NOT NULL,
  `added_at` timestamp NOT NULL DEFAULT (CURRENT_TIMESTAMP)
);

CREATE TABLE `profile_cover_video` (
  `settings_id` tinyint PRIMARY KEY NOT NULL,
  `video_url` varchar(2048) NOT NULL,
  `video_history` json
);

CREATE TABLE `quiz_attempts` (
  `attempt_id` bigint PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `quiz_id` int NOT NULL,
  `user_id` int NOT NULL,
  `attempt_number` tinyint NOT NULL,
  `status` varchar(20) NOT NULL DEFAULT 'in_progress',
  `question_snapshot` json NOT NULL,
  `answer_state` json NOT NULL,
  `started_at` datetime NOT NULL,
  `completed_at` datetime
);

CREATE TABLE `quiz_questions` (
  `question_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `quiz_id` int NOT NULL,
  `question_text` text,
  `image_path` text,
  `correct_answer` varchar(255) NOT NULL,
  `options` json,
  `question_kind` varchar(24) NOT NULL DEFAULT 'multiple_choice',
  `prompt_media_type` varchar(10) NOT NULL DEFAULT 'text',
  `target_category` varchar(20),
  `target_item_key` varchar(100),
  `display_order` int NOT NULL DEFAULT '0'
);

CREATE TABLE `quiz_results` (
  `result_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `quiz_id` int NOT NULL,
  `user_id` int NOT NULL,
  `score` int,
  `total_questions` int,
  `completed_at` datetime
);

CREATE TABLE `quizzes` (
  `quiz_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `created_by` int NOT NULL,
  `title` varchar(150) NOT NULL,
  `description` text,
  `status` varchar(20) DEFAULT 'active',
  `created_at` datetime
);

CREATE TABLE `search_history` (
  `search_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `search_keyword` text,
  `search_result` longtext,
  `media_path` varchar(255),
  `media_type` varchar(20),
  `search_type` varchar(50),
  `searched_at` datetime,
  `translation_id` int,
  `model_id` int
);

CREATE TABLE `sign_materials` (
  `material_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `category` varchar(30) NOT NULL,
  `item_key` varchar(100) NOT NULL,
  `sign_label` varchar(100) NOT NULL,
  `image_path` varchar(500),
  `media_type` ENUM ('image', 'video') NOT NULL DEFAULT 'image',
  `explanation` text,
  `status` ENUM ('draft', 'published') NOT NULL DEFAULT 'draft',
  `created_at` datetime
);

CREATE TABLE `translation_prediction_candidates` (
  `candidate_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `item_id` int NOT NULL,
  `candidate_ordinal` tinyint NOT NULL,
  `candidate_label` varchar(100) NOT NULL,
  `confidence_score` decimal(5,2) NOT NULL
);

CREATE TABLE `translation_prediction_items` (
  `item_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `translation_id` int NOT NULL,
  `item_ordinal` int NOT NULL,
  `predicted_label` varchar(100) NOT NULL,
  `confidence_score` decimal(5,2),
  `created_at` datetime NOT NULL DEFAULT (CURRENT_TIMESTAMP)
);

CREATE TABLE `translations` (
  `translation_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `mode` varchar(30) NOT NULL,
  `input_type` varchar(30) NOT NULL,
  `input_text` text,
  `predicted_text` text,
  `result_type` varchar(20),
  `confidence_score` decimal(5,2),
  `model_version` varchar(50),
  `latency_ms` int,
  `created_at` datetime,
  `model_id` int,
  `source_type` ENUM ('webcam', 'upload', 'practice')
);

CREATE TABLE `user_learning_progress` (
  `progress_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `category` varchar(20) NOT NULL,
  `item_key` varchar(100) NOT NULL,
  `completed_at` datetime
);

CREATE TABLE `user_sessions` (
  `session_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `refresh_token_hash` varchar(255) NOT NULL,
  `device_name` varchar(150),
  `platform` varchar(30) NOT NULL,
  `created_at` datetime,
  `expires_at` datetime NOT NULL,
  `last_seen_at` datetime,
  `revoked_at` datetime,
  `ip_address` varchar(45),
  `device_type` varchar(20),
  `revoked_by` int,
  `end_reason` varchar(20),
  `offline_at` datetime
);

CREATE TABLE `users` (
  `user_id` int PRIMARY KEY NOT NULL AUTO_INCREMENT,
  `username` varchar(100),
  `email` varchar(255) NOT NULL,
  `password_hash` varchar(255) NOT NULL,
  `profile_photo` varchar(500),
  `role` varchar(20) NOT NULL DEFAULT 'user',
  `status` varchar(20) NOT NULL DEFAULT 'pending',
  `created_at` datetime,
  `updated_at` datetime,
  `failed_login_attempts` int NOT NULL DEFAULT '0',
  `locked_until` datetime,
  `trail_effect_id` int,
  `click_effect_id` int,
  `trail_effect_size` int NOT NULL DEFAULT '24',
  `click_effect_size` int NOT NULL DEFAULT '26',
  `special_tag` varchar(60),
  `trees_claimed` int NOT NULL DEFAULT '0',
  `donation_tree_types` json,
  `pointer_effect_id` int,
  `pointer_effect_size` tinyint NOT NULL DEFAULT '26',
  `pointer_effect_enabled` tinyint(1) NOT NULL DEFAULT '1',
  `profile_border_effect_id` int
);

CREATE INDEX `idx_activity_user` ON `account_activity_log` (`user_id`, `created_at`);

CREATE UNIQUE INDEX `uq_ai_models_key` ON `ai_models` (`model_key`);

CREATE UNIQUE INDEX `uq_donations_voucher_no` ON `donations` (`voucher_no`);

CREATE UNIQUE INDEX `uq_donations_transaction_ref` ON `donations` (`transaction_ref`);

CREATE INDEX `idx_donations_user_status` ON `donations` (`user_id`, `status`);

CREATE INDEX `idx_donations_status_created` ON `donations` (`status`, `created_at`);

CREATE INDEX `fk_donations_reviewer` ON `donations` (`reviewed_by`);

CREATE INDEX `fk_donations_evidence_requester` ON `donations` (`evidence_requested_by`);

CREATE UNIQUE INDEX `uq_eval_protocols_name` ON `eval_protocols` (`protocol_name`);

CREATE INDEX `fk_1` ON `feedbacks` (`user_id`);

CREATE UNIQUE INDEX `uq_feedback_contact_token` ON `feedbacks` (`user_id`, `contact_token`);

CREATE INDEX `fk_1` ON `login_history` (`user_id`);

CREATE UNIQUE INDEX `uq_model_accuracy_eval` ON `model_accuracy` (`model_version`, `evaluated_at`);

CREATE INDEX `idx_model_accuracy_model` ON `model_accuracy` (`model_id`);

CREATE INDEX `idx_model_accuracy_protocol` ON `model_accuracy` (`protocol_id`);

CREATE INDEX `fk_model_accuracy_model` ON `model_accuracy` (`model_id`);

CREATE INDEX `fk_model_accuracy_protocol` ON `model_accuracy` (`protocol_id`);

CREATE UNIQUE INDEX `uq_model_accuracy_model_protocol` ON `model_accuracy` (`model_id`, `protocol_id`, `evaluated_at`);

CREATE UNIQUE INDEX `uq_model_class_evaluation` ON `model_class_accuracies` (`model_id`, `protocol_id`, `class_label`, `evaluated_at`);

CREATE INDEX `idx_model_class_label` ON `model_class_accuracies` (`model_id`, `class_label`);

CREATE INDEX `fk_model_class_protocol` ON `model_class_accuracies` (`protocol_id`);

CREATE INDEX `idx_notifications_recipient_read` ON `notifications` (`recipient_id`, `is_read`, `created_at`);

CREATE INDEX `fk_1` ON `otp` (`user_id`);

CREATE UNIQUE INDEX `uq_quiz_user_attempt` ON `quiz_attempts` (`quiz_id`, `user_id`, `attempt_number`);

CREATE INDEX `idx_quiz_attempt_user_status` ON `quiz_attempts` (`user_id`, `quiz_id`, `status`);

CREATE INDEX `fk_1` ON `quiz_questions` (`quiz_id`);

CREATE INDEX `fk_1` ON `quiz_results` (`quiz_id`);

CREATE INDEX `fk_2` ON `quiz_results` (`user_id`);

CREATE INDEX `fk_1` ON `quizzes` (`created_by`);

CREATE INDEX `fk_1` ON `search_history` (`user_id`);

CREATE INDEX `idx_search_history_user_time` ON `search_history` (`user_id`, `searched_at`);

CREATE INDEX `idx_search_history_translation` ON `search_history` (`translation_id`);

CREATE INDEX `idx_search_history_model` ON `search_history` (`model_id`);

CREATE UNIQUE INDEX `uq_sign_materials_category_item_key` ON `sign_materials` (`category`, `item_key`);

CREATE UNIQUE INDEX `uq_prediction_candidate_ordinal` ON `translation_prediction_candidates` (`item_id`, `candidate_ordinal`);

CREATE UNIQUE INDEX `uq_translation_prediction_item` ON `translation_prediction_items` (`translation_id`, `item_ordinal`);

CREATE INDEX `idx_prediction_item_label` ON `translation_prediction_items` (`predicted_label`);

CREATE INDEX `fk_1` ON `translations` (`user_id`);

CREATE INDEX `idx_translations_created_at` ON `translations` (`created_at`);

CREATE INDEX `idx_translations_mode` ON `translations` (`mode`);

CREATE INDEX `idx_translations_confidence` ON `translations` (`confidence_score`);

CREATE INDEX `idx_translations_model` ON `translations` (`model_id`);

CREATE INDEX `idx_translations_user_created` ON `translations` (`user_id`, `created_at`);

CREATE UNIQUE INDEX `uniq_user_cat_item` ON `user_learning_progress` (`user_id`, `category`, `item_key`);

CREATE UNIQUE INDEX `refresh_token_hash` ON `user_sessions` (`refresh_token_hash`);

CREATE INDEX `fk_1` ON `user_sessions` (`user_id`);

CREATE UNIQUE INDEX `username` ON `users` (`username`);

CREATE UNIQUE INDEX `email` ON `users` (`email`);

CREATE INDEX `fk_users_profile_border_effect` ON `users` (`profile_border_effect_id`);

ALTER TABLE `donations` ADD CONSTRAINT `fk_donations_user` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`) ON DELETE CASCADE;

ALTER TABLE `donations` ADD CONSTRAINT `fk_donations_reviewer` FOREIGN KEY (`reviewed_by`) REFERENCES `users` (`user_id`) ON DELETE SET NULL;

ALTER TABLE `donations` ADD CONSTRAINT `fk_donations_evidence_requester` FOREIGN KEY (`evidence_requested_by`) REFERENCES `users` (`user_id`) ON DELETE SET NULL;

ALTER TABLE `feedbacks` ADD CONSTRAINT `fk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `login_history` ADD CONSTRAINT `fk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `model_accuracy` ADD CONSTRAINT `fk_model_accuracy_model` FOREIGN KEY (`model_id`) REFERENCES `ai_models` (`model_id`);

ALTER TABLE `model_accuracy` ADD CONSTRAINT `fk_model_accuracy_protocol` FOREIGN KEY (`protocol_id`) REFERENCES `eval_protocols` (`protocol_id`);

ALTER TABLE `model_class_accuracies` ADD CONSTRAINT `fk_model_class_model` FOREIGN KEY (`model_id`) REFERENCES `ai_models` (`model_id`);

ALTER TABLE `model_class_accuracies` ADD CONSTRAINT `fk_model_class_protocol` FOREIGN KEY (`protocol_id`) REFERENCES `eval_protocols` (`protocol_id`);

ALTER TABLE `notifications` ADD CONSTRAINT `fk_notifications_recipient` FOREIGN KEY (`recipient_id`) REFERENCES `users` (`user_id`) ON DELETE CASCADE;

ALTER TABLE `otp` ADD CONSTRAINT `fk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `quiz_questions` ADD CONSTRAINT `fk_1` FOREIGN KEY (`quiz_id`) REFERENCES `quizzes` (`quiz_id`);

ALTER TABLE `quiz_results` ADD CONSTRAINT `fk_1` FOREIGN KEY (`quiz_id`) REFERENCES `quizzes` (`quiz_id`);

ALTER TABLE `quiz_results` ADD CONSTRAINT `fk_2` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `quizzes` ADD CONSTRAINT `fk_1` FOREIGN KEY (`created_by`) REFERENCES `users` (`user_id`);

ALTER TABLE `search_history` ADD CONSTRAINT `fk_search_history_user` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `search_history` ADD CONSTRAINT `fk_search_history_translation` FOREIGN KEY (`translation_id`) REFERENCES `translations` (`translation_id`) ON DELETE SET NULL;

ALTER TABLE `search_history` ADD CONSTRAINT `fk_search_history_model` FOREIGN KEY (`model_id`) REFERENCES `ai_models` (`model_id`) ON DELETE SET NULL;

ALTER TABLE `translation_prediction_candidates` ADD CONSTRAINT `fk_prediction_candidate_item` FOREIGN KEY (`item_id`) REFERENCES `translation_prediction_items` (`item_id`) ON DELETE CASCADE;

ALTER TABLE `translation_prediction_items` ADD CONSTRAINT `fk_prediction_item_translation` FOREIGN KEY (`translation_id`) REFERENCES `translations` (`translation_id`) ON DELETE CASCADE;

ALTER TABLE `translations` ADD CONSTRAINT `fk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `translations` ADD CONSTRAINT `fk_translations_model` FOREIGN KEY (`model_id`) REFERENCES `ai_models` (`model_id`);

ALTER TABLE `user_learning_progress` ADD CONSTRAINT `fk_ulp_user` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `user_sessions` ADD CONSTRAINT `fk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `users` ADD CONSTRAINT `fk_users_profile_border_effect` FOREIGN KEY (`profile_border_effect_id`) REFERENCES `profile_border_effects` (`effect_id`) ON DELETE SET NULL;

ALTER TABLE `account_activity_log` ADD FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `account_activity_log` ADD FOREIGN KEY (`admin_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `cursor_effect_selections` ADD FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `cursor_effect_selections` ADD FOREIGN KEY (`effect_id`) REFERENCES `cursor_effects` (`effect_id`);

ALTER TABLE `quiz_attempts` ADD FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`);

ALTER TABLE `quiz_attempts` ADD FOREIGN KEY (`quiz_id`) REFERENCES `quizzes` (`quiz_id`);
