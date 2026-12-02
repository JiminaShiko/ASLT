-- Signrest: publish the shipped alphabet and word videos in sign_materials,
-- so Admin -> Sign Materials and Learning read the same catalogue.
--
-- Run once in your MySQL client, after selecting the ASLT database:
--   USE `your_database_name`;
--   SOURCE seed_sign_materials.sql;      -- or paste this file into the client
--
-- INSERT IGNORE relies on the existing unique key (category, item_key). A row you
-- already added or uploaded through the admin page (for example A, B or hello) is
-- left untouched, so running this twice is safe.

INSERT IGNORE INTO `sign_materials`
  (`category`, `item_key`, `sign_label`, `image_path`, `media_type`, `explanation`, `status`, `created_at`)
VALUES
  ('asl', 'A', 'A', '/text_to_sign_demo/alphabet/A.png', 'image', NULL, 'published', NOW()),
  ('asl', 'B', 'B', '/text_to_sign_demo/alphabet/B.png', 'image', NULL, 'published', NOW()),
  ('asl', 'C', 'C', '/text_to_sign_demo/alphabet/C.png', 'image', NULL, 'published', NOW()),
  ('asl', 'D', 'D', '/text_to_sign_demo/alphabet/D.png', 'image', NULL, 'published', NOW()),
  ('asl', 'E', 'E', '/text_to_sign_demo/alphabet/E.png', 'image', NULL, 'published', NOW()),
  ('asl', 'F', 'F', '/text_to_sign_demo/alphabet/F.png', 'image', NULL, 'published', NOW()),
  ('asl', 'G', 'G', '/text_to_sign_demo/alphabet/G.png', 'image', NULL, 'published', NOW()),
  ('asl', 'H', 'H', '/text_to_sign_demo/alphabet/H.png', 'image', NULL, 'published', NOW()),
  ('asl', 'I', 'I', '/text_to_sign_demo/alphabet/I.png', 'image', NULL, 'published', NOW()),
  ('asl', 'J', 'J', '/text_to_sign_demo/alphabet/J.mp4', 'video', NULL, 'published', NOW()),
  ('asl', 'K', 'K', '/text_to_sign_demo/alphabet/K.png', 'image', NULL, 'published', NOW()),
  ('asl', 'L', 'L', '/text_to_sign_demo/alphabet/L.png', 'image', NULL, 'published', NOW()),
  ('asl', 'M', 'M', '/text_to_sign_demo/alphabet/M.png', 'image', NULL, 'published', NOW()),
  ('asl', 'N', 'N', '/text_to_sign_demo/alphabet/N.png', 'image', NULL, 'published', NOW()),
  ('asl', 'O', 'O', '/text_to_sign_demo/alphabet/O.png', 'image', NULL, 'published', NOW()),
  ('asl', 'P', 'P', '/text_to_sign_demo/alphabet/P.png', 'image', NULL, 'published', NOW()),
  ('asl', 'Q', 'Q', '/text_to_sign_demo/alphabet/Q.png', 'image', NULL, 'published', NOW()),
  ('asl', 'R', 'R', '/text_to_sign_demo/alphabet/R.png', 'image', NULL, 'published', NOW()),
  ('asl', 'S', 'S', '/text_to_sign_demo/alphabet/S.png', 'image', NULL, 'published', NOW()),
  ('asl', 'T', 'T', '/text_to_sign_demo/alphabet/T.png', 'image', NULL, 'published', NOW()),
  ('asl', 'U', 'U', '/text_to_sign_demo/alphabet/U.png', 'image', NULL, 'published', NOW()),
  ('asl', 'V', 'V', '/text_to_sign_demo/alphabet/V.png', 'image', NULL, 'published', NOW()),
  ('asl', 'W', 'W', '/text_to_sign_demo/alphabet/W.png', 'image', NULL, 'published', NOW()),
  ('asl', 'X', 'X', '/text_to_sign_demo/alphabet/X.png', 'image', NULL, 'published', NOW()),
  ('asl', 'Y', 'Y', '/text_to_sign_demo/alphabet/Y.png', 'image', NULL, 'published', NOW()),
  ('asl', 'Z', 'Z', '/text_to_sign_demo/alphabet/Z.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'eat', 'Eat', '/text_to_sign_demo/word/eat.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'family', 'Family', '/text_to_sign_demo/word/family.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'friend', 'Friend', '/text_to_sign_demo/word/friend.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'good', 'Good', '/text_to_sign_demo/word/good.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'hello', 'Hello', '/text_to_sign_demo/word/hello.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'help', 'Help', '/text_to_sign_demo/word/help.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'name', 'Name', '/text_to_sign_demo/word/name.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'sad', 'Sad', '/text_to_sign_demo/word/sad.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'school', 'School', '/text_to_sign_demo/word/school.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'happy', 'Happy', '/text_to_sign_demo/word/happy.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'drink', 'Drink', '/text_to_sign_demo/word/drink.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'thanks', 'Thanks', '/text_to_sign_demo/word/thanks.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'love', 'Love', '/text_to_sign_demo/word/love.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'bye', 'Bye', '/text_to_sign_demo/word/bye.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'sorry', 'Sorry', '/text_to_sign_demo/word/sorry.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'yes', 'Yes', '/text_to_sign_demo/word/yes.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'no', 'No', '/text_to_sign_demo/word/no.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'please', 'Please', '/text_to_sign_demo/word/please.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'bad', 'Bad', '/text_to_sign_demo/word/bad.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'home', 'Home', '/text_to_sign_demo/word/home.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'me', 'Me', '/text_to_sign_demo/word/me.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'my', 'My', '/text_to_sign_demo/word/my.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'you', 'You', '/text_to_sign_demo/word/you.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'your', 'Your', '/text_to_sign_demo/word/your.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'what', 'What', '/text_to_sign_demo/word/what.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'where', 'Where', '/text_to_sign_demo/word/where.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'who', 'Who', '/text_to_sign_demo/word/who.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'want', 'Want', '/text_to_sign_demo/word/want.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'need', 'Need', '/text_to_sign_demo/word/need.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'like', 'Like', '/text_to_sign_demo/word/like.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'go', 'Go', '/text_to_sign_demo/word/go.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'come', 'Come', '/text_to_sign_demo/word/come.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'stop', 'Stop', '/text_to_sign_demo/word/stop.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'more', 'More', '/text_to_sign_demo/word/more.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'water', 'Water', '/text_to_sign_demo/word/water.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'understand', 'Understand', '/text_to_sign_demo/word/understand.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'now', 'Now', '/text_to_sign_demo/word/now.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'today', 'Today', '/text_to_sign_demo/word/today.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'work', 'Work', '/text_to_sign_demo/word/work.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'wait', 'Wait', '/text_to_sign_demo/word/wait.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'finish', 'Finish', '/text_to_sign_demo/word/finish.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'sleep', 'Sleep', '/text_to_sign_demo/word/sleep.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'bathroom', 'Bathroom', '/text_to_sign_demo/word/bathroom.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'hungry', 'Hungry', '/text_to_sign_demo/word/hungry.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'thirsty', 'Thirsty', '/text_to_sign_demo/word/thirsty.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'when', 'When', '/text_to_sign_demo/word/when.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'why', 'Why', '/text_to_sign_demo/word/why.mp4', 'video', NULL, 'published', NOW()),
  ('wlasl', 'how', 'How', '/text_to_sign_demo/word/how.mp4', 'video', NULL, 'published', NOW());

-- The other videos in Front-end/text_to_sign_demo/word are not part of the shipped
-- word model's vocabulary, so the camera test cannot verify them. Add one through
-- Admin -> Sign Materials if you want it in the library anyway; Learning shows it
-- with the camera test disabled.
