# AI Sign Language Word Translator

Project documentation. Section headings follow
`Assignments/AI_Final_Project_Documentation_Template.docx`.
`TODO` marks a fact that only the team can fill.

## Cover Page

- **Project Title:** Signrest
- **Project Group / Team:** Group 3
- **Student Names and IDs:** TODO
- **Institution / Department:** TODO
- **Submission Date:** 16/12/2026

## Abstract

Deaf and hard-of-hearing people often cannot communicate freely with hearing
people, because few hearing people know sign language. Most tools translate
only fingerspelled letters, but real conversation needs words. This project
builds a web system that translates American Sign Language (ASL) to text and
text to sign. MediaPipe finds the hand landmarks, and small CPU models classify
them: an MLP for letters and digits, with a separate motion model for J and Z,
and a convolutional GRU network for 48 common words. The models use public data.
The measured results are 68.7% for the ASL alphabet model (landmark), 85.7%
for the ASL number model (landmark) and 64.9% for the ASL word model (video).
Text to sign returns the stored sign images and videos. The system adds text to
speech, accounts, translation history and an admin dashboard.

## Acknowledgement

We formally acknowledge the strategic guidance provided by Headmaster U Min Thu Kha, Vice Principal U Kyaw Soe, IT Department Head Daw Aye Thandar Lwin, Project Advisor Daw Theint Shwe Yee Win, Daw Aye Nandar Bo, U Kyaw Zay Oo, Daw Tin Moe Khine, Daw May Phyu Tun, Daw Khin Wai Wai Kyaw and Daw Khine Khine Oo. Their guidance and support were crucial to the success of this project. We also deeply appreciate the dedication and collaborative work of our team members. Their shared knowledge and hard work greatly improved the quality and scope of this system.

## Team Members

| Name | ID | Role |
| --- | --- | --- |
| Zin Linn Htet | 2431035 | Leader (Admin & User Backend, Testing) |
| Zin Moe Hein | 2431070 | Member (Admin & User Backend, Model Training) |
| Kyi Sin Lat | 2431050 | Member (User Frontend, Backend & Diagrams) |
| Shoon Lae Nay Chi | 2431093 | Member (Admin Frontend, Backend & Diagrams) |
| Wai Yan Oo | 2431009 | Member (Documentation) |
| Wai Lin Htun | 2431044 | Member (PowerPoint, Data Research) |

## Table of Contents

In Word, apply Heading styles and use References → Table of Contents.

## List of Figures

Generate in Word with References → Insert Table of Figures.

## List of Tables

Generate in Word with References → Insert Table of Figures (choose Table captions).

## CHAPTER 1 — INTRODUCTION

### 1.1 Background

- Sign language is the first language of many Deaf people. Most hearing people
  do not learn it, so daily talk needs an interpreter or writing.
- American Sign Language (ASL) uses hand shape, position and movement. A static
  photo can show a letter. Most words need a short movement.
- Cameras and MediaPipe now give cheap hand landmarks. A small model can read
  these landmarks on a normal CPU, without a graphics card.

### 1.2 Problem Statement

- Fingerspelling tools translate one letter at a time. Users must spell each
  word, which is slow for a real conversation.
- Word-level models need video data and more compute. Public word datasets are
  large but noisy, and a small team has limited time and hardware.
- In the dark, accuracy can be low. The camera cannot read the hand sign
  perfectly in the dark.
- The users also need one place to see history, practise signs, and for the
  administrator to watch model accuracy.

### 1.3 Aim

Build a working web system that translates common ASL signs to text and typed
text back to sign media, using models that run on a CPU.

### 1.4 Objectives

1. Train a letter and digit model for A–Z and 0–9, with a separate motion
   model for J and Z.
2. Train a word model for 48 common daily words, plus REST and OTHER classes.
3. Build sign → text with three inputs: live webcam, photo upload, video upload.
4. Build text → sign that shows the stored sign image or video for each word.
5. Store translation history and model accuracy in a database.
6. Build user accounts, a practice page, and an admin dashboard.
7. Measure the models on held-out data and report the real numbers.

### 1.5 Proposed Solution

- The browser sends camera frames to a Flask server. The server finds landmarks
  with MediaPipe and classifies them.
- Letters use an MLP with 71 features per hand. A small window model handles the
  J and Z strokes. Digits use the same letter pipeline with a 10-class model.
- Words use a network of two 1-D convolution layers and two bidirectional GRU
  layers over a 200-number feature vector per clip. A word is typed only when
  the reading is confident and clearly ahead of the runner-up.
- The translation page shows the typed text, Speak (text to speech), space,
  back and clear. Text → sign shows stored sign media for each supported word.

### 1.6 Scope of the Project

- **Included:** ASL alphabet A–Z (J and Z by motion), digits 0–9, 48 daily words,
  live webcam, photo and video upload, text to sign, accounts, history, practice
  page, admin dashboard.
- **Platform:** web browser plus a Python server, CPU only.
- **Excluded:** continuous signing, full ASL grammar, other sign languages, and
  words outside the trained vocabulary.

### 1.7 Significance of the Project

- Gives Deaf and hearing users a quick tool for common words, digits and
  fingerspelling.
- Helps students practise letters and words with instant feedback.
- Shows that landmark models can work on a normal CPU, which keeps the cost low
  for a school or clinic.

### 1.8 Target Users and Stakeholders

| User | Need |
|---|---|
| Deaf and hard-of-hearing users | Sign to text for common words and spelling |
| Hearing users | Understand a sign, and turn text into a sign |
| Students and teachers | Practise letters and words, see accuracy |
| Administrator | User management, accuracy reports, feedback review |

### 1.9 Limitations

- The letter model scores 68.7% pooled cross-dataset accuracy. Some letters are
  weak: N 0.3%, T 14.1%, M 15.9%.
- The number model scores 85.7% pooled cross-dataset accuracy. The weakest
  digits are 6 (74.5%), 2 (76.1%) and 1 (76.9%).
- The word model scores 64.9% top-1 on the signer-disjoint test set. Six words
  are weakest: thanks, love, friend, no, happy, hello.
- The three models are measured on public datasets, not on live webcam users.
- In the dark, accuracy can be low. The camera cannot read the hand sign
  perfectly in the dark.
- The word vocabulary is 48 words plus REST and OTHER. A sign outside this set
  should be reported as uncertain, but it is not guaranteed.
- MediaPipe costs about 45–52 ms per frame, so the webcam path is about 20 fps.
- The system needs a webcam, a running server, and a database connection.

### 1.10 Report Organisation

- **Chapter 1** gives the problem, aim, objectives, scope and limits.
- **Chapter 2** reviews related systems and research.
- **Chapter 3** gives the analysis and design, with diagrams.
- **Chapter 4** describes the datasets and the EDA.
- **Chapter 5** describes the three AI models and their training.
- **Chapter 6** describes the implementation of the web system.
- **Chapter 7** gives the tests and the model evaluation.
- **Chapter 8** discusses the results against the objectives.
- **Chapter 9** gives the conclusion and future work.

## CHAPTER 2 — LITERATURE REVIEW & RELATED WORK

### 2.1 Introduction

This chapter reviews ASL recognition data, methods and systems. It focuses on
isolated signs, landmark-based models, and tools that translate in one or both
directions. The aim is to show what exists, what works, and what this project
adds.

### 2.2 Domain Background

- **ASL** is a visual language with its own grammar. It is not English signed
  word by word.
- **Fingerspelling** uses one hand shape per letter. J and Z need a movement.
- **Isolated sign** means one sign per clip, with a clear start and end. This
  project reads isolated signs only.
- **Gloss** is the written label for a sign, for example `thank-you`.
- **Signer-independent test** means the test signers are not in the training
  data. It gives a fair estimate for a new user. A random split gives higher
  numbers and hides the real difficulty.

### 2.3 Existing Systems

- **PopSign** is a smartphone game that helps hearing parents of deaf children
  learn signs. Its dataset has 250 ASL signs from 47 signers, recorded on phone
  cameras (Starner et al., 2023). It is a learning game with recognition, not a
  general translator.
- **ASL Citizen** is a crowdsourced dictionary dataset with 83,399 videos for
  2,731 signs from 52 signers. The authors show webcam sign retrieval from a
  dictionary, with 63% accuracy and recall-at-10 of 91% on unseen signers
  (Desai et al., 2023).
- **Kaggle Isolated Sign Language Recognition** (Google, 2022) gave competitors
  landmark data for 250 signs. Top entries reached about 0.88 accuracy on the
  private leaderboard. The output is a label, not an application.
- **Sign language dictionary apps** show a video for a typed word. They do not
  recognise a user's sign, so they support one direction only.

### 2.4 Related Research

- Li et al. (2020) released WLASL: 2,000 words, 21,083 videos and 119 signers.
  Pose-based and appearance-based models reached about 62.6% top-10 on 2,000
  classes. The paper shows that word-level recognition is hard at this scale.
- Desai et al. (2023) show that a supervised classifier trained on consented,
  crowdsourced video can retrieve signs from unseen signers. They report 63%
  accuracy, which sets a realistic level for dictionary retrieval.
- Starner et al. (2023) show that phone selfie video is enough for a useful
  learning app. The data is large but each sign is short and isolated.
- Zhang et al. (2020) describe MediaPipe Hands. It finds 21 hand landmarks per
  frame on a CPU. Many later systems use these landmarks instead of raw pixels.

### 2.5 AI Approaches for the Problem

| Approach | Strength | Limitation |
|---|---|---|
| Pixel CNN on images | Simple, learns shape directly | Needs the same framing and light; transfers poorly across signers |
| Landmark MLP per frame | Very small and fast on CPU; no background bias | Cannot read motion; loses skin and shape detail |
| Landmark sequence model (CNN + GRU/LSTM) | Reads movement over time | Needs more data and tuning; slower to train |
| Pose or skeleton transformer | Strong on large datasets | Large models; heavier to deploy |
| Detection then classification | Works with a normal webcam | The detector is often the slowest part |

This project uses a landmark MLP for letters and digits, a small window model
for the J and Z strokes, and a CNN + bidirectional GRU for words. This keeps
the system on a CPU and matches the data we have.

### 2.6 Comparison of Existing Work

| Study / System | Year | Method / Technology | Dataset / Context | Strengths | Limitations / Gap |
|---|---|---|---|---|---|
| WLASL (Li et al.) | 2020 | Pose and appearance models | 2,000 words, 21,083 videos, 119 signers | Large public word benchmark | Benchmark only; about 62.6% top-10 |
| ASL Citizen (Desai et al.) | 2023 | Supervised classifiers on video | 2,731 signs, 83,399 videos, 52 signers | Consented data; signer-independent test | Dictionary retrieval only, one direction |
| PopSign (Starner et al.) | 2023 | Phone video recognition in a game | 250 signs, 47 signers | Real users, real phone cameras | Learning game, not a translator |
| Kaggle ISLR (Google) | 2022 | Landmark sequence models | 250 signs, competition data | Strong accuracy on unseen signers | Competition metric only; no product |

### 2.7 Research / System Gap

- Most public work is a dataset benchmark or a one-direction dictionary lookup.
- Few open systems put letters, digits and whole words in one web app with both
  sign → text and text → sign.
- Accuracy tracking for an administrator, and text to speech in the same page,
  are also rare in student projects.
- This project does not aim for a new state-of-the-art model. It aims for a
  complete, honest, CPU-only system over a small vocabulary, with measured
  results and clear limits.

### 2.8 Summary

The review shows good public data and strong sequence models, but few complete
two-way tools. The next chapters describe the system design, the data, and the
models that close this gap at a student-project scale.

## CHAPTER 3 — SYSTEM ANALYSIS & DESIGN

### 3.1 System Overview

The system has four parts:

- **Browser pages** (HTML, CSS, JavaScript) for landing, login, user home,
  translation, practice, profile and admin.
- **Flask server** (`Backend/app.py`) that serves the pages, the auth flow, the
  admin pages and the JSON APIs.
- **AI models** in `Model/` that read landmarks and return a letter, digit or
  word.
- **MySQL database** for users, translations, model accuracy, materials,
  quizzes, feedback and settings.

One server and one origin serve both pages and API, so there is no CORS problem
in normal use.

### 3.2 Stakeholder / User Roles

| Role | Permissions |
|---|---|
| Visitor | See the landing page, sign up, log in, reset the password |
| User (pending) | Must verify the OTP before full access |
| User (active) | Translate (sign → text, text → sign), speak the text, view own history, use the practice page and ranking, send feedback, edit the profile |
| Admin | Manage users, view overview and accuracy, manage quizzes and sign materials, read and reply to feedback, view donations and notifications, change cursor settings |

### 3.3 Functional Requirements

| Req. ID | Requirement | Actor | Priority |
|---|---|---|---|
| FR-01 | Sign up, log in, verify OTP, reset password | Visitor, User | High |
| FR-02 | Live sign → text for letters and digits | User | High |
| FR-03 | Live sign → text for whole words | User | High |
| FR-04 | Sign → text from an uploaded photo or video | User | High |
| FR-05 | Text → sign: show stored sign media for typed text | User | High |
| FR-06 | Speak the typed text (text to speech) | User | Medium |
| FR-07 | Save each translation in the history | System | High |
| FR-08 | Practise with quizzes and see the ranking | User | Medium |
| FR-09 | Admin: users, accuracy, quizzes, materials, feedback | Admin | High |
| FR-10 | Show model accuracy and per-class results | Admin | Medium |

### 3.4 Non-Functional Requirements

| Req. ID | Category | Requirement / Target | Verification |
|---|---|---|---|
| NFR-01 | Performance | CPU only; webcam path near 20 fps | Measured: MediaPipe 45–52 ms per frame |
| NFR-02 | Security | Password hashes, OTP expiry, session tokens; secrets only in `.env` | Code review, manual test |
| NFR-03 | Usability | One page per task; clear result, predictions and status lines | UI review |
| NFR-04 | Reliability | A failed model call shows a message and does not break the page | Error paths in `user/api.py` |
| NFR-05 | Maintainability | Blueprints per area; models in separate folders; one requirements file | Project structure |

### 3.5 Hardware Requirements

- A computer with a working webcam for sign → text.
- CPU only. No graphics card is needed.
- About 6 GB free disk for the training datasets (development only).
- The server machine must reach the MySQL database.

### 3.6 Software Requirements

| Item | Version / Tool |
|---|---|
| Operating system | Windows 11 (tested) |
| Language | Python 3.13 or newer; HTML, CSS, JavaScript |
| Web framework | Flask 3.1.3 |
| AI runtime | MediaPipe 1.2.2, PyTorch 2.14.1, ONNX Runtime 1.31.1, NumPy 2.5.3 |
| Database | MySQL (or TiDB), `mysql-connector-python` 26.10.0 |
| Front-end CSS | Tailwind CSS 3.4.17 (build step only) |
| External services | AgentMail (email), Pusher (live admin updates), Stripe (donations), Google OAuth, Cloudinary (uploads) |
| Tools | Git, VS Code, Kaggle account for the datasets |

### 3.7 System Architecture

```text
Browser (HTML/CSS/JS)
   |  fetch / page request
   v
Flask app  --- blueprints ---> MySQL database
   |                |
   |                +--> AgentMail (OTP, replies), Stripe (donations),
   |                     Pusher (admin realtime), Google OAuth
   v
Model layer: MediaPipe landmarks -> letter MLP / J-Z motion / digit model
                               \-> word CNN + BiGRU
```

- The browser sends camera frames as JPEG, or a file for upload.
- `user/api.py` keeps one session object per user, so frames stay in order.
- The model returns text, confidence and top-3 predictions.
- The server writes the result to the database and sends it back.

![System architecture](../Diagrams/Architecture/system_architecture.png)

*Figure: System architecture (browser, Flask server, AI pipeline, database and external services). Source: `Diagrams/Architecture/system_architecture.png`.*

### 3.8 Use Case Diagram

Actors: Visitor, User, Admin.

Main user cases: sign up, log in, reset password, translate sign → text (live or
upload), translate text → sign, speak the text, practise a quiz, view ranking,
edit the profile, send feedback, donate.

Main admin cases: log in as admin, manage users, view overview and accuracy,
manage quizzes, manage sign materials, reply to feedback, view donations,
change cursor settings.

Existing files: `Diagrams/Usecase/User.usecase(AI).pdf` and
`Diagrams/Usecase/Admin_Usecase_AI.pdf`.

> **TODO:** insert both use case diagrams with figure captions.

### 3.9 Data Flow Diagram (DFD)

- **Context (level 0):** User sends a frame or text; the system returns text,
  sign media or speech. Admin sends a request; the system returns reports.
- **Level 1:** frame → landmark extraction → classification → history store;
  text → sign lookup → media response.

![Context diagram (level 0 DFD)](../Diagrams/DFD/context_diagram.png)

*Figure: Context diagram (level 0 DFD) for Signrest.*

![Level 1 DFD](../Diagrams/DFD/level_1_dfd.png)

*Figure: Level 1 DFD: authentication, sign to text, text to sign, learning and admin. Source: `Diagrams/DFD/`.*

### 3.10 Activity Diagram / Workflow

The key workflow is "start camera → hold a sign → read result → type text":

1. User opens the translation page and starts the camera.
2. The page sends frames at a fixed rate; the server drops late frames.
3. The model votes over a window and holds the reading.
4. When the reading is stable, the letter or word is added to the text.
5. The user can speak, space, back or clear the text.

Existing files: `Diagrams/Flowchart/User_Flowchart_AI.drawio.pdf`,
`Diagrams/Flowchart/Login_Flowchart_AI.drawio.pdf` and
`Diagrams/Flowchart/Admin Flowchart of Signrest.pdf`.

> **TODO:** insert an activity diagram for the translation workflow.

### 3.11 Sequence Diagram

Scenario: live letter translation.

1. Browser → API: `POST /api/live/start` with settings. API returns `session_id`.
2. Browser → API: `POST /api/live/frame` with the JPEG frame and `seq`.
3. API → model: read landmarks and classify; the session adds a letter when the reading is stable.
4. API → browser: text, confidence, top-3 predictions.
5. On stop (`POST /api/live/stop`), API → database: `record_translation` saves the translation and its top-3 items.

![Sequence diagram for a live letter session](../Diagrams/Sequence/sequence_diagram.png)

*Figure: Sequence diagram for a live letter session. Source: `Diagrams/Sequence/sequence_diagram.png`.*

### 3.12 Database Design / ERD

The latest ERD contains 28 tables. It shows users connected to translations, sessions, quiz activity, feedback, donations, notifications, account activity and learning progress; quizzes connected to questions, results and attempts; `ai_models` connected to accuracy records; and translations connected to prediction items and candidates. It also includes cursor and profile settings.

![Entity relationship diagram (ERD)](../Diagrams/ER/Signrest.png)

*Figure: Entity relationship diagram (ERD). Source: `Diagrams/ER/Signrest.png`; PDF: `Diagrams/ER/ER_Signrest.pdf`; SQL: `Diagrams/ER/Signrest.sql`.*

### 3.13 Data Dictionary

| Table | Field | Type | Key / Constraint | Description |
|---|---|---|---|---|
| users | user_id | int | PK | User id |
| users | email | varchar(255) | unique, not null | Login email |
| users | password_hash | varchar(255) | not null | Hashed password |
| users | role | varchar(20) | default `user` | `user` or `admin` |
| users | status | varchar(20) | default `pending` | Account state |
| translations | translation_id | int | PK | Translation id |
| translations | user_id | int | FK → users | Owner |
| translations | mode | varchar(30) | not null | `sign_to_text` or `text_to_sign` |
| translations | predicted_text | text | — | Result text |
| translations | confidence_score | decimal(5,2) | 0–100 | Model confidence |
| model_accuracy | accuracy_id | int | PK | Row id |
| model_accuracy | model_name | varchar(150) | not null | Model label |
| model_accuracy | accuracy_percentage | decimal(5,2) | 0–100 | Measured accuracy |
| sign_materials | material_id | int | PK | Sign media id |
| sign_materials | sign_label | varchar(100) | not null | Word or letter |
| sign_materials | image_path | varchar(500) | — | Image or video path |
| quizzes | quiz_id | int | PK | Quiz id |
| quizzes | created_by | int | FK → users | Admin author |
| quiz_results | result_id | int | PK | Result id |
| quiz_results | score | int | — | Correct answers |

### 3.14 UI/UX Design / Wireframes

- One main action per page, with the result always visible.
- The translation page shows the camera, the result tag, the prediction list,
  the metrics, and the typed text bar.
- Colours: forest green on paper tones. Buttons carry text labels (`space`,
  `back`, `clear`, `Speak`), so colour is not the only signal.
- The layout stacks on a narrow screen.

Existing pages: `Front-end/user_homepage/translation.html`,
`main_dashboard.html`, `learning.html`, `profile.html`, and the admin pages.

The design is shown by the screenshots in Section 6.10:

- Landing page and login page: Figure 10 and Figure 11.
- Translation page (sign to text, upload, text to sign): Figure 12 to Figure 14.
- Learning studio, leaderboard, profile and donation: Figure 15 to Figure 18.
User cursor settings: Figure 19.
- Admin pages (dashboard, accuracy, quiz manager, users and sessions, cursor, sign materials): Figure 20 to Figure 25.


## CHAPTER 4 — DATASET PREPARATION & EXPLORATORY DATA ANALYSIS

### 4.1 Dataset Description

| Item | Letters | Words | Numbers |
|---|---|---|---|
| Dataset name | grassknoted ASL Alphabet, Massey fingerspelling, danrasband ASL test, rushil ASL Alphabet | ASL Citizen, PopSign ASL v1.0 | numberscore, vignonantoine combined, deeppythonist, kabilan03 |
| Source | Kaggle public datasets | Microsoft Research; NeurIPS 2023 dataset | Kaggle public datasets |
| Licence | GPL 2.0, research use, CC0, research use | ASL Citizen licence; PopSign terms | CC0, ODbL, MIT, research use |
| Data type | RGB images, 200×200 and cropped frames | MP4 video, converted to landmarks | RGB images, 100×100 to 400×400 |
| Total samples | 152,250 images (78,000 + 65,774 + 780 + 7,696) | 83,399 videos, 52 signers; 2,160 PopSign clips in training | 18,762 images; 14,013 with landmarks |
| Features / classes | 26 letter folders | 48 words + REST + OTHER = 50 classes | 10 digit folders, 0–9 |
| Target / label | Letter | Word gloss | Digit |
| Format | JPEG/PNG | Landmark arrays `[T, 136, 3]` | Landmark rows, 71 features |

The project plan named Sign Language MNIST and WLASL. The build uses the four
letter sets above instead, because they give real photos and independent
signers. That change made an honest cross-dataset number possible.

### 4.2 Data Collection

- All data is public. The team recorded no images or videos of any person.
- Letter images come from the Kaggle download cache (`kagglehub`).
- Number images come from four Kaggle sets through the same cache.
- Word videos come from the ASL Citizen release and a small PopSign subset.
- MediaPipe converts every frame to landmarks. The raw video is not used by the
  model, and webcam frames are never saved.
- Both word datasets were collected with consent. The licences allow research
  use only.

### 4.3 Exploratory Data Analysis (EDA)

#### 4.3.1 Data Overview

- Letters: 152,250 images in 26 folders. Each set has its own camera, crop and
  signers.
- Words: one landmark array per clip, `[T, 136, 3]`. 136 points are 27 pose,
  67 face and 2 × 21 hand points.
- Numbers: 14,013 landmark rows from 18,762 images. Each row is one hand with
  71 features, the same as a letter.
- Letter classes are the 26 letters. J and Z are kept as shapes in the training
  data and handled at run time by the motion model.

#### 4.3.2 Statistical Analysis

- Letter and number features: 71 numbers per hand (xy, tip distances, finger
  curl, thumb).
- Word features: 200 numbers per clip, from 64 resampled frames.
- Clip length varies. The median WLASL word has about 10 videos (from the EDA
  report); ASL Citizen has about 30 per sign.

#### 4.3.3 Missing Value Analysis

- Letter and number images: no missing pixels.
- Word landmarks: NaN where MediaPipe saw no hand. Gaps of up to 5 frames are
  bridged before features are built. Longer gaps stay as missing evidence.
- Word clips with no usable hand are dropped.

#### 4.3.4 Duplicate Data Analysis

- The early EDA found 0 duplicate rows in Sign Language MNIST and 0 duplicate
  metadata rows in WLASL.
- Duplicates were measured in the cached grassknoted set: 87,028 images,
  87,000 unique, 28 exact duplicates. The other three letter sets (massey,
  danrasband, rushil) and all four number sets are not cached locally, so
  cross-dataset duplicates were not checked.

#### 4.3.5 Feature / Data Distribution

- grassknoted: 3,000 images per letter, all 26 letters.
- Massey: about 2,600–3,100 per letter, 5 non-native signers, Kinect frames.
- danrasband: 30 per letter, 780 images.
- rushil: about 256–322 per letter, 7,696 images.
- Numbers: numberscore has 1,500 per digit on one camera; kabilan03 has 2,062
  images from 218 students at 100×100; combined has about 95–120 per digit at
  400×400; deeppythonist has 56 train + 14 test per class.
- The styles differ a lot. Massey is the minority style and the weakest holdout.

#### 4.3.6 Class / Label Distribution

- Letter classes are balanced inside each set but not across sets.
- Word classes are uneven. Six words score lowest: thanks, love, friend, no,
  happy, hello (the "weak6" group).
- REST and OTHER are added on purpose, so idle frames and unknown signs have a
  label. They are not words.
- Digit classes are balanced inside each set. numberscore has an `unknown` folder;
  it is excluded, so the number model has no OTHER class.

#### 4.3.7 Relationship / Correlation Analysis

Not applied. Landmark coordinates are not independent features, and a
correlation table would not change a decision. The useful check was the
cross-dataset result in 4.3.9.

#### 4.3.8 Outlier / Anomaly Analysis

- Frames with no hand are common at the start and end of a clip. They form the
  REST class.
- Some videos are much longer than others. Resampling to 64 frames removes the
  length effect.
- Some hand shapes are signed differently by one signer. Massey signs M and N
  with splayed fingers. These are valid cases, not errors.
- Number images are often small. MediaPipe found a hand in 48.9% on the first
  try and 74.7% after the retry ladder, so 4,749 images were dropped.

#### 4.3.9 EDA Findings Summary

| Finding | Evidence | Decision |
|---|---|---|
| Data style changes the result more than the model | Massey 56.3% vs grassknoted 79.9% | Use leave-one-dataset-out and report pooled accuracy |
| Landmark gaps are common | NaN frames in the arrays | Bridge gaps up to 5 frames; drop clips with no hand |
| Clip length varies widely | `[T, 136, 3]` arrays | Resample every clip to 64 frames |
| Six words are much weaker | weak6 table in `REPORT_WORDS.md` | Keep them, report them separately, keep the confidence gate |
| Digit data has the same style gap | numberscore 81.9% vs combined 98.1% | Report digits per dataset |
| Class counts differ across letter sets | `data/datasets.json` | Train on all signers equally; no resampling |

### 4.4 Data Preprocessing

| Step | Method / Parameters | Reason | Before / After Evidence |
|---|---|---|---|
| Cleaning | Drop frames and clips with no usable hand | A frame without a hand has no signal | Clip count per split |
| Missing values | NaN kept; interior gaps up to 5 frames bridged | A 2-frame flicker is not a lost hand | `features.py` comment and tests |
| Duplicates | Not removed for the shipped sets | 28 exact duplicates in grassknoted (87,028 images); cross-dataset check not run | grassknoted MD5 hash check |
| Encoding / labels | Folder name or gloss to class index | One label per class | `vocab.json`, label maps |
| Scaling / normalisation | Centre on shoulders, scale by shoulder width, flip y so up is up; train mean/std inside the model | Removes camera distance and body size | Same vector in training and live |
| Feature engineering | 71 numbers per letter hand; 200 numbers per word clip | Small, fast, and the same for every input | Feature width check at load |
| Image preprocessing | MediaPipe landmarks, not pixels | No background or skin bias; CPU only | 21 hand points per frame |
| Detection retries (numbers) | Try direct → 0.3 → upscale/pad → flip → CLAHE, stop at the first hand | Number images are small or low contrast | Recall 48.9% → 74.7% |
| Other | Resample every word clip to 64 frames | Fixed input length | `[64, 200]` tensor |

The pipeline is one direction only: frame → landmarks → features → model. The
live path calls the same functions as training, so the two cannot drift apart.

### 4.5 Dataset Splitting

| Subset | Ratio / Rule | Sample Count | Purpose |
|---|---|---|---|
| Letters — train | All usable images except the held-out set | 63,101–123,951 images | Fit the model |
| Letters — test | One whole dataset per fold | 124,663 held-out images over 4 folds | Cross-dataset evaluation |
| Words — train | Official ASL Citizen train signers + 2,160 PopSign clips | 4,406 samples / 91 signers | Fit the model |
| Words — validation | Official validation signers | 84–109 samples per group | Tune, early stop |
| Words — test | Official test signers | 1,243 samples / 944 videos / 11 signers | Final held-out evaluation |
| Words — PopSign test | PopSign val+test signers | 720 videos | Second, independent style |
| Numbers — train | All usable images except the held-out dataset | 3,661–13,328 images per fold | Fit the model |
| Numbers — test | One whole dataset per fold | 14,013 held-out images | Cross-dataset evaluation |

Split strategy and leakage prevention:

- Letters and numbers use leave-one-dataset-out, so no test image comes from a
  dataset the model saw.
- Words use the official signer-disjoint split. A check confirms that no
  (source, signer) pair appears in both training and a held-out split.
- A random split would score higher and would overstate live accuracy. It is
  not used.

### 4.6 Chapter Summary

The data is public, large and clean enough to train all three models. The main
difficulty is style: cameras, signers and hand shapes differ between datasets.
The splits test that difficulty on purpose. Chapter 5 shows the three models and
their training.

## CHAPTER 5 — AI MODEL DEVELOPMENT

### 5.1 AI Task Definition

Four supervised classification tasks work together:

1. **Letter:** one hand shape → 1 of 24 classes (A–Y, no J or Z).
2. **J / Z motion:** a 1.2 s landmark window → `J`, `Z` or `neither`.
3. **Number:** one static hand shape → 1 of 10 digits (0–9).
4. **Word:** one isolated clip → 1 of 50 classes (48 words + REST + OTHER).

### 5.2 Baseline / Candidate Approaches

| Candidate | Result / Reason |
|---|---|
| Pixel CNN on 28×28 images | Rejected: needs the same crop and light; weak cross-dataset transfer |
| Landmark MLP 128-64 | Chosen: about 19.4 k parameters, 4,552 hands/s, about 0.2 ms per hand |
| Wider MLP 256-128 | Tested: 64.8% vs 65.3% pooled, no gain for 48% more parameters |
| Gradient boosting | Tested in the ablation: no gain over the MLP |
| Word: CNN + BiGRU | Chosen: reads motion; about 0.38 M parameters; CPU only |
| Number: MLP 128-64 on the letter pipeline | Chosen: 85.7% pooled; same 71 features and feature code |

### 5.3 Model Selection

- The input is always landmarks, never raw pixels. This removes background,
  skin colour and light from the input, and it is cheap on a CPU.
- An MLP is enough for a single hand shape. The ablation shows a wider network
  does not help, so the smaller one ships.
- Digits are static hand shapes like letters. The number model reuses the 71
  features and the 128-64 MLP, and changes only the labels and the weights.
- A shape-only model cannot name J or Z, because both need a stroke. A second
  window model reads the stroke.
- Words need time order. A 1-D CNN finds local motion, and a bidirectional GRU
  reads the order of the whole clip.
- Every model fits the 20 fps webcam path: the detector costs far more than the
  classifier.

### 5.4 Model Architecture / Algorithm

**Letter model** (`Model/asl_landmark_app/src/model.py`)

```text
71 features -> Linear 128 -> BatchNorm -> ReLU -> Dropout 0.25
            -> Linear 64  -> BatchNorm -> ReLU -> Dropout 0.25
            -> Linear 24 logits
```

**Number model** (`Model/numberModel/src/config.py`; the network code is shared)

```text
71 features -> Linear 128 -> BatchNorm -> ReLU -> Dropout 0.25
            -> Linear 64  -> BatchNorm -> ReLU -> Dropout 0.25
            -> Linear 10 logits
```

**J / Z model** (`src/jz_model.py`, `src/jz_features.py`)

```text
1.2 s window of landmarks -> 190 window features
   -> Linear 128 -> ReLU -> Dropout 0.2 -> Linear 64 -> ReLU -> Dropout 0.2
   -> Linear 3 (J, Z, neither)
```

**Word model** (`Model/videoModel/src/model.py`)

```text
[64, 200] -> standardise (train mean/std inside the model)
          -> Conv1d 64, GroupNorm, GELU, MaxPool/2
          -> Conv1d 96, GroupNorm, GELU, MaxPool/2
          -> BiGRU 96, 2 layers, dropout 0.3
          -> max over time (192)
          -> Linear 50 logits
```

Mean and standard deviation are stored in the checkpoint, so the live path uses
the same numbers as training.

### 5.5 Training Configuration

| Parameter | Letter model | Word model | Number model |
|---|---|---|---|
| Framework | PyTorch 2.14.1 (CPU) | PyTorch 2.14.1 (CPU) | PyTorch 2.14.1 (CPU) |
| Optimiser | AdamW | AdamW | AdamW |
| Learning rate | 1e-3 | 1e-3, OneCycle | 1e-3 |
| Weight decay | 1e-4 | 1e-4 | 1e-4 |
| Loss | Cross-entropy, label smoothing 0.05 | Cross-entropy, label smoothing 0.05 | Cross-entropy, label smoothing 0.05 |
| Epochs | 80 (30 per cross-dataset fold) | 55 of 60 max | 80 (30 per cross-dataset fold) |
| Batch size | 256 | 64 | 256 |
| Early stop | Patience 12; LR × 0.5 after 5 flat epochs | Patience 8 on val top-1 | Patience 12; LR × 0.5 after 5 flat epochs |
| Input | 71 numbers per hand | `[64, 200]` per clip | 71 numbers per hand |
| Seed | 0 | 20261117 (reported run) | 0 |
| Hardware | CPU only | CPU only | CPU only |

### 5.6 Training Procedure

- Letter training repeats four times, once per held-out dataset. Each run
  trains on the other three and tests on the unseen one.
- Number training uses the same four-fold loop over its four number datasets,
  with 10 classes and no motion stage.
- Mini-batches are balanced by class. Augmentation adds scale, rotation, noise,
  landmark dropout and mirroring.
- Word training uses the official train signers, checks the validation split
  every epoch, and keeps the best checkpoint. Three seeds were run to measure
  the spread (about ±1.7 points).
- Every random choice comes from the seed. The live path and the training path
  call the same feature functions.
- The classifier is exported to ONNX. A parity test compares PyTorch and ONNX
  logits (largest difference about 2e-6; same top-1 for every check).

### 5.7 Hyperparameter Tuning / Experiments

| Experiment | Change | Validation / Result | Decision |
|---|---|---|---|
| EXP-01 | MLP 128-64 vs MLP 256-128 | 65.3% vs 64.8% pooled | Keep the smaller MLP |
| EXP-02 | Feature sets (base vs + thumb features) | 65.3% vs 65.5% (71 dims) | Keep 71 features |
| EXP-03 | Style weight 1.0 vs down-weight the minority style | Neutral on pooled accuracy | Keep every style equally |
| EXP-04 | J/Z hand rule vs trained J/Z model | The model reads strokes the rule misses | Keep the trained model, rule as fallback |

No large hyperparameter search was done. The defaults came from the first clean
run, and each change was kept only if the held-out number moved beyond the
measured run-to-run spread (about 0.7 points).

### 5.8 Model Evaluation Metrics

| Metric | Use |
|---|---|
| Accuracy (pooled) | Headline letter number: every held-out image counts once |
| Accuracy (macro) | Mean of the four datasets, so a small set cannot hide a weak one |
| Top-1 / top-5 | Word accuracy on signer-disjoint clips |
| Macro over words | Stops a frequent word from hiding a weak one |
| Precision / recall / F1 | Per-class check where classes are uneven |
| Confusion matrix | Shows which letters or words are swapped |
| Correct-commit recall | Share of true words the live rule actually typed |
| Live replay | Held-out clips through the real `update()` path, not a camera |

### 5.9 Model Saving / Versioning

- Letter model: `models/asl_all.pt` (PyTorch) and `asl_all.onnx`, with a sidecar
  JSON that records features, labels, dropout and build date. Shipped build:
  2026-11-21.
- Number model: `Model/numberModel/models/asl_numbers.pt` and a sidecar JSON
  with the 0–9 labels and the same 71-feature definition. Shipped build:
  2026-12-01.
- J/Z model: `models/jz_motion.pt`, with its own metadata.
- Word model: one checkpoint plus ONNX, with the label list, standardisation
  buffers and decision policy in the metadata. Shipped build: 2026-12-06,
  daily-48 vocabulary.
- The shipped files and the live path share the same feature code, so a model
  cannot silently load with the wrong feature width.

### 5.10 Model Deployment / Inference Pipeline

1. The browser sends a JPEG frame or an uploaded file.
2. The server decodes it and runs MediaPipe. One hand (letters and digits) or
   the full body (words) becomes landmarks.
3. Feature code turns landmarks into 71 numbers (letter or digit) or a
   `[64, 200]` clip.
4. The model returns class probabilities.
5. A vote and hold window smooths letters and digits. Words use a confidence
   floor and a margin over the runner-up; below it the screen says `uncertain`
   and types nothing.
6. The result goes to the page and, for saved sessions, to the database.

### 5.11 Responsible AI / Ethical Considerations

- **Consent and privacy:** all training data is public and consented. Webcam
  frames are used and dropped in the same call; the system does not save them.
- **Bias:** the four letter sets differ in signer, skin tone, camera and style.
  Massey (5 non-native signers) is the hardest holdout. Accuracy is lower there,
  and the report shows it.
- **Bias in the number data:** the four sets differ in camera and signer too.
  numberscore is the weakest holdout at 81.9%; combined reaches 98.1%.
- **Weak classes:** N, T and M are unreliable letters; digits 6, 2 and 1 are
  the weakest. The UI shows confidence and top-3 predictions, so the user can
  see doubt.
- **No live accuracy claim:** all numbers are offline, held-out results. Live
  webcam use is not measured on real Deaf users.
- **Human oversight:** the tool is an aid. It does not replace a qualified
  interpreter, and it must not be used for medical, legal or emergency talk.

## CHAPTER 6 — SYSTEM IMPLEMENTATION

### 6.1 Development Environment

- Windows 11, Python 3.13/3.14, CPU only, no GPU.
- Editor: VS Code. Version control: Git.
- Packages are pinned in one `requirements.txt` at the repository root.
- Node.js is used once, to build Tailwind CSS (`npm run build:css`).

### 6.2 Project Structure

```text
ASLT/
  Backend/            Flask app, auth, admin, user APIs
    admin/            overview, users, accuracy, quizzes, materials
    login_signup_pages/  signup, login, OTP, Google, forgot password
    user/             api.py (translation), text_to_sign, learning, feedback
  Front-end/          static pages, CSS, JS
    user_homepage/    translation, dashboard, learning, profile
    HTML/Admin/       admin pages
  Model/
    asl_landmark_app/ letter MLP, J/Z model, reports
    numberModel/      digit 0–9 MLP, reuses the letter pipeline
    videoModel/       word CNN + BiGRU, reports
  db/migrations/      SQL schema and data migrations
  Diagrams/           ER, use case, flowchart files
  Doc/                proposal, EDA report, this document
```

### 6.3 Frontend Implementation

- Plain HTML, CSS and JavaScript. No front-end framework.
- `translation.html` is one page with tabs: live sign, text to sign, upload.
  It holds the camera card, the result tag, the prediction list, the metrics,
  and the typed text bar.
- Modes: Letters, Numbers, Words. Buttons that belong to one mode are hidden
  with the `letters-only` class.
- Upload accepts a photo or a video file. The page shows a loading state and
  then the result.
- `learning.html` runs quizzes and shows the leaderboard.
- Admin pages share a shell with a sidebar.
- Forms check input in the browser and show server errors in a status line.

### 6.4 Backend Implementation

- One Flask app (`Backend/app.py`) registers a blueprint per area.
- Pages are served as static files from `Front-end/`, so one origin serves both
  pages and APIs.
- `user/api.py` defines the translation API. It keeps one session object per
  user and drops late frames, so frames stay in order.
- Every route validates the JSON body and returns `{"error": ...}` with a 4xx or
  5xx code on failure.
- Translation results are written to the database by `record_translation`.
- Admin routes check the role before they run.

### 6.5 AI Model Integration

- Models load once at startup and stay in memory.
- A frame becomes landmarks with MediaPipe, then features with the same code as
  training, then class probabilities.
- Letters and digits vote over a window and hold the reading before they type;
  the digit model is a 10-class head on the same 71 features. Words use a
  confidence floor and a margin over the runner-up.
- J and Z come from the motion model; if its weights are missing, a hand-written
  rule is the fallback.
- ONNX is available as an alternative backend (`onnx`) and gives the same
  top-1 on the parity checks.
- Text to sign looks up stored media in `sign_materials`; it does not generate a
  new video.

### 6.6 Database Implementation

- MySQL with `mysql-connector-python`. TLS uses `Backend/ca.pem`.
- Schema and changes live in `db/migrations/` as numbered SQL files
  (`001_schema.sql` to `005_model_class_accuracies.sql`).
- Tables are created with `CREATE TABLE IF NOT EXISTS`, so a rerun is safe.
- Translation inserts store the mode, input type, predicted text, confidence and
  latency. Prediction items keep the top-3 labels for later review.

### 6.7 Authentication and Authorization

- Sign up creates a `pending` user and sends a 6-digit OTP by email.
- Login checks the password with `werkzeug.security.check_password_hash` and a
  Flask session cookie. Google OAuth is an alternative login.
- Password reset uses the same OTP flow.
- Passwords are stored only as hashes.
- Admin pages check `role = 'admin'`. Admin actions on users can ban,
  deactivate or reactivate an account, and revoke sessions.
- Login history and user sessions are stored for the admin view.

### 6.8 Admin Dashboard

- Overview: user counts, translation counts, recent activity.
- Users: list, search, detail, ban, deactivate, reactivate, revoke sessions.
- Accuracy: model list, evaluations, prediction logs, per-class accuracy, and
  feedback on a wrong prediction.
- Quiz manager: quizzes, questions, media, distractors.
- Materials: sign media that text to sign uses.
- Feedback: read and reply.
- Donations and notifications.
- Cursor settings: add, activate or inactivate an effect.
- Live updates use Pusher Channels.

### 6.9 External APIs / Services

| Service | Purpose | Failure handling |
|---|---|---|
| AgentMail + Svix | OTP email and the signed reply webhook | Error is shown; OTP can be resent |
| Pusher Channels | Live admin session updates | Page falls back to polling |
| Stripe Checkout | Card donations | Return page shows the result; webhook is verified |
| Google OAuth | Sign in with Google | Falls back to email login |
| Cloudinary | Uploaded media and images | Upload error is returned to the page |

All keys stay in `.env`. No key is written in the repository or in this report.

### 6.10 UI Screenshots

> **TODO:** insert screenshots with figure numbers and captions:
> login, user dashboard, translation page (letters), translation page (words),
> text-to-sign result, practice page, admin overview, admin accuracy.

### 6.11 Implementation Challenges

- **Frame order:** two frames can arrive out of order. The word session drops a
  frame with an older sequence number, so the landmark buffer stays in time
  order.
- **Model drift:** training and live code could use different features. The
  standardisation now lives inside the model, so both paths share it.
- **Speed:** MediaPipe costs 45–52 ms per frame. The camera path is capped near
  20 fps; the classifier itself is below 1 ms.
- **Closing MediaPipe:** its native close can block for tens of seconds. The
  session closes in a background thread, so stop is instant.
- **Weak classes:** letters N, M and T, digits 6, 2 and 1, and six words
  transfer badly. The fix was data analysis, not a bigger model; the report
  shows each confused pair.
- **Remaining problem:** no live test with Deaf users. Accuracy numbers are
  offline only.

### API Endpoint Documentation

| Endpoint | Method | Purpose | Input / Request | Output / Response | Auth |
|---|---|---|---|---|---|
| `/api/health` | GET | Check the model API | — | Models and status | None |
| `/api/predict-photo` | POST | Sign → text for one photo | JPEG/PNG | Text, confidence, top-3 | User |
| `/api/predict-word-video` | POST | Word from a video | Video file | Word, confidence | User |
| `/api/live/start` | POST | Start a letter session | Settings | `session_id` | User |
| `/api/live/frame` | POST | Send one frame | JPEG, `seq` | Text, predictions, metrics | Session |
| `/api/live/action` | POST | Space, back or clear | `session_id`, `action` | Updated text | Session |
| `/api/live/stop` | POST | Stop and save | `session_id` | Final text, saved id | Session |
| `/api/words/live/start` | POST | Start a word session | Settings | `session_id` | User |
| `/api/words/live/frame` | POST | Send one frame | JPEG, `seq` | Word state, text | Session |
| `/api/words/live/action` | POST | Space, back or clear | `session_id`, `action` | Updated text | Session |
| `/api/numbers/live/start` | POST | Start a digit session | Settings | `session_id` | User |
| `/api/numbers/live/frame` | POST | Send one frame | JPEG, `seq` | Digit state, text | Session |
| `/api/numbers/live/action` | POST | Space, back or clear | `session_id`, `action` | Updated text | Session |
| `/api/numbers/live/stop` | POST | Stop and save | `session_id` | Final text, saved id | Session |
| `/api/text-to-sign` | POST | Text → sign | Text | Matched sign media | User |
| `/api/tts` | POST | Speak the text | Text, language | Audio | User |
| `/api/login` | POST | Log in | Email, password | Session, OTP step | None |
| `/api/signup` | POST | Create an account | Name, email, password | OTP sent | None |
| `/api/admin/overview` | GET | Admin summary | — | Counts | Admin |

### Database Tables Summary

| Table | Purpose | Primary Key | Relationships |
|---|---|---|---|
| users | Accounts and roles | user_id | Parent of most tables |
| otp | One-time codes | otp_id | → users |
| login_history | Login attempts | login_id | → users |
| user_sessions | Active sessions | session_id | → users |
| translations | Translation history | translation_id | → users, ai_models |
| model_accuracy | Model scores | accuracy_id | → ai_models, eval_protocols |
| prediction_feedback | Admin feedback on a result | feedback_id | → translations, users |
| sign_materials | Sign media for text → sign | material_id | — |
| quizzes | Practice quizzes | quiz_id | → users |
| quiz_questions | Questions per quiz | question_id | → quizzes |
| quiz_results | User scores | result_id | → quizzes, users |
| feedbacks | User feedback | feedback_id | → users |
| cursor_effects | Cursor themes | effect_id | — |
| user_settings | Chosen cursor effect | setting_id | → users, cursor_effects |

## CHAPTER 7 — TESTING & EVALUATION

### 7.1 Testing Objectives

- Prove that each API and helper does what its contract says.
- Prove that the three models are measured on data they never saw.
- Find the weak letters and words and state them honestly.
- Check access control, input validation and secret handling.

### 7.2 Test Environment

- Windows 11, Python 3.14, CPU only.
- Tests run with `python -m unittest`; `pytest` is not installed.
- Backend tests use Flask's test client and mock the database where needed.
- Model tests use the shipped feature code and small synthetic inputs.
- Model numbers come from the offline reports, not from a live camera.

### 7.3 Unit Testing

- `Backend/tests/`: 13 files, 85 tests. They cover admin accuracy, overview,
  profile, quiz routes, contact, donations, feedback, live space action, quiz
  limits and schema, quiz workflow, search history and user profile.
- `Model/videoModel/tests/`: 20 tests. They cover the word feature builder,
  segmentation and live rule logic.
- `Front-end/tests/test_frontend_merge.py`: 5 tests. They check local asset
  paths and the donation merge.

### 7.4 Integration Testing

- The live tests call the real Flask routes with a mocked session object, so the
  JSON path from route to session and back is tested.
- `test_live_space_action.py` posts `space` to `/api/live/action` and checks the
  returned text.
- The word model has a parity check: PyTorch and ONNX give the same top-1 on
  every checked clip.
- No automated test starts a camera. The camera path is checked by replaying
  cached clips through `update()`.

### 7.5 System / Functional Testing

| Test ID | Feature / Scenario | Expected Result | Status |
|---|---|---|---|
| TC-01 | Sign up, receive OTP, verify | Account becomes active | Not run (TODO) |
| TC-02 | Log in with a wrong password | Error message, no session | Not run (TODO) |
| TC-03 | Live letter: hold A | `A` appears in the text bar | Not run (TODO) |
| TC-04 | Live word: sign `hello` | `hello` is typed, or `uncertain` | Not run (TODO) |
| TC-05 | Upload a letter photo | Predicted letter and confidence | Not run (TODO) |
| TC-06 | Type text and press Show signs | Matching sign media appear | Not run (TODO) |
| TC-07 | Press Speak | The text is read aloud | Not run (TODO) |
| TC-08 | Admin opens Accuracy | Model rows and per-class data load | Not run (TODO) |
| TC-09 | User opens an admin URL | Access is refused | Not run (TODO) |

These cases need a manual pass with the running app and a camera. They are not
claimed as passed.

### 7.6 User Acceptance Testing (UAT)

No UAT was conducted. The team did not test with Deaf or hard-of-hearing users.

> **TODO:** run a small UAT and fill the table (participant role, task, feedback,
> action taken).

### 7.7 AI Model Testing

| Metric | Value | Test Set / Method |
|---|---|---|
| Letter accuracy, pooled | 68.7% [68.4–69.0] | Leave-one-dataset-out, 124,663 images |
| Letter accuracy, macro | 79.0% | Mean of the four held-out sets |
| Letter, unseen hands | 85.7% | Massey A+B → C+D+E, 35,893 images |
| Number accuracy, pooled | 85.7% [85.1–86.2] | Leave-one-dataset-out, 14,013 images |
| Number accuracy, macro | 93.1% | Mean of the four held-out sets |
| Number, unseen hands | 98.0% | deeppythonist official test split, 547 images |
| Word top-1, all classes | 64.9% | ASL Citizen official test signers, 50 classes |
| Word top-1, words only | 83.0% | Same clips, REST and OTHER removed from the argmax |
| Word top-1 on PopSign | 83.2% | PopSign val+test signers, 720 videos |
| Word live replay, typed share | 64.2% of word clips | 646 held-out clips, 0.85 gate |
| Word live replay, typed precision | 94.5% of typed words | Same replay; 83.1% over all commits |

Error analysis:

- N (0.3%), T (14.1%), M (15.9%), C (38.8%), Q (45.5%) and G (50.5%) are the
  weakest letters.
- Most letter errors are cross-dataset style errors. One signer signs M and N
  with splayed fingers, which the model reads as other letters.
- The weakest digits are 6 (74.5%), 2 (76.1%) and 1 (76.9%). Most digit errors
  are one finger off, such as 1 → 0 and 2 → 0.
- Word errors cluster in the weak6 group: thanks, love, friend, no, happy,
  hello. `thanks` is the hardest word.
- REST and OTHER lower the all-class word number on purpose. That is why the
  words-only number is reported.

![Letter confusion matrix (cross-dataset)](images/AlphabetConfusion.jpg)

**Figure 26:** Letter confusion matrix (cross-dataset)

![Number confusion matrix (cross-dataset)](images/numberConfusion.jpg)

**Figure 27:** Number confusion matrix (cross-dataset)

![Word confusion matrix (row fraction)](images/WordConfusion1.jpg)

**Figure 28:** Word confusion matrix (held-out live segments, row fraction)

### 7.8 Performance Testing

| Measure | Value | Method |
|---|---|---|
| MediaPipe hand detection | 45–52 ms per frame | Measured at any resolution, CPU |
| Webcam path | about 20 fps | Frame loop, limited by MediaPipe |
| Letter and number classifier | about 0.2 ms per hand | MLP 128-64, CPU |
| Classifier on ONNX | 0.232 → 0.036 ms | About 6× faster than PyTorch |
| Live code path, no camera | 90 of 95 letter blocks, median 74 fps | `src/live.py` replay |
| Word model parameters | about 0.38 M | Checkpoint metadata |

The detector, not the classifier, sets the speed. No GPU is needed.

### 7.9 Security Testing

Reviewed, not pen-tested:

- Passwords are stored with `generate_password_hash` and checked with
  `check_password_hash`.
- OTP codes expire and are single purpose.
- Admin routes check the role; user routes use the session user id.
- All keys are read from `.env`. No key is in the repository or in this report.
- Uploads are decoded as images before use; a bad file returns an error.
- Session revoke and ban are tested in the backend suite.

### 7.10 Testing Summary

| Suite | Tests | Result |
|---|---|---|
| Backend `unittest` | 85 | Pass, 0 fail |
| Word model `unittest` | 20 | Pass, 0 fail |
| Front-end merge test | 5 | Pass, 0 fail |
| JavaScript page tests | 2 files | Not run (Node.js not installed) |
| Letter app unit tests | none | No test folder; the model has reports only |
| Number app unit tests | none | No test folder; reports only |
| Manual functional cases | 9 | Not run (TODO) |
| UAT | 0 | Not done |

The automated suites pass. They do not cover the camera, the browser UI or real
users. Those gaps are stated in 7.5 and 7.6.

## CHAPTER 8 — RESULTS & DISCUSSION

### 8.1 Overview of Completed System

- Sign → text works from a live camera, a photo and a video.
- Three live modes: letters, digits and words.
- Text → sign returns stored sign media for the supported vocabulary.
- Speak reads the typed text aloud.
- Accounts, OTP email, Google login, password reset and profile editing work.
- History, practice quizzes, leaderboard, feedback and donations are in place.
- The admin dashboard shows users, accuracy, logs, quizzes, materials and
  feedback.

> **TODO:** insert one overview screenshot of the translation page.

### 8.2 AI Model Results

- Letter model: 68.7% pooled cross-dataset accuracy over 124,663 held-out
  images. Macro 79.0%. Unseen-hand capture group 85.7%.
- Number model: 85.7% pooled cross-dataset accuracy over 14,013 held-out
  images. Macro 93.1%. Unseen hands 98.0% on the deeppythonist split.
- Word model: 64.9% top-1 on the official signer-disjoint test set over all 50
  classes. With REST and OTHER removed from the argmax it is 83.0%, and 83.2%
  on the PopSign signers.
- Live replay at the shipped 0.85 gate types a word for 64.2% of word clips,
  and 94.5% of the typed words are correct (83.1% over all commits).
- The letter classifier reads a hand in about 0.2 ms; MediaPipe is the cost.

### 8.3 Software System Results

- One Flask server serves the pages and the APIs, so there is one origin.
- Frame order is preserved by a sequence check; a late frame is dropped, not
  applied.
- Space, back and clear work in all three live modes.
- The Speak button reads the typed text with the server TTS.
- The backend suite (85 tests) and the word model suite (20 tests) pass.

### 8.4 Requirement Achievement

| Objective | Evidence / Feature / Result | Status |
|---|---|---|
| Letter and digit model for A–Z and 0–9, with J/Z motion | MLP 128-64 plus `jz_motion.pt`; 68.7% letters, 85.7% digits pooled | Achieved |
| Word model for 48 words + REST/OTHER | CNN + BiGRU, 50 classes, 64.9% top-1 | Achieved |
| Sign → text: live, photo, video | `/api/live/*`, `/api/predict-photo`, `/api/predict-word-video` | Achieved |
| Text → sign | `/api/text-to-sign`, `sign_materials` table | Achieved |
| History and accuracy in a database | `translations`, `model_accuracy`, admin pages | Achieved |
| Accounts, practice page, admin dashboard | Login flow, `learning.html`, admin shell | Achieved |
| Measure models on held-out data | `REPORT.md`, `REPORT_WORDS.md`, Chapter 7 | Achieved |

### 8.5 Discussion

- **Strength:** the system is complete end to end and runs on a CPU. The same
  feature code serves training and live use.
- **Strength:** the evaluation is honest. Signer-disjoint and leave-one-dataset
  splits show the real difficulty, and weak classes are named.
- **Trade-off:** landmark models are fast and background-free, but they lose
  skin and shape detail. That is why N, M and T fail across datasets.
- **Trade-off:** a small vocabulary of 48 words and 10 digits keeps training
  and use realistic, but it limits real conversation.
- **Error source:** most remaining errors are data style, not model capacity. A
  wider MLP and gradient boosting changed little.
- **Gap:** no live test with Deaf users. The offline numbers are a ceiling
  estimate, not a measured user experience.

### 8.6 Comparison with Baseline / Related Work

| Work | Scope | Reported result | Difference from this project |
|---|---|---|---|
| WLASL (Li et al., 2020) | 2,000 words, video | about 62.6% top-10 | Much larger vocabulary; benchmark only |
| ASL Citizen (Desai et al., 2023) | 2,731 signs, dictionary retrieval | 63% accuracy | One direction; no typed sentence or TTS |
| PopSign (Starner et al., 2023) | 250 signs, phone game | Not reported as a single number here | Learning game, not a translator |
| This project | 26 letters, 10 digits, 48 words | 68.7% letters, 85.7% digits, 64.9% words | Two-way web app, CPU only, small vocabulary |

The numbers are not directly comparable: the datasets, class counts and
protocols differ. The table compares scope, not a league position.

### 8.7 Limitations

- Vocabulary: 48 words. Signs outside it should be refused, but refusal is not
  guaranteed.
- Letters: six letters are weak, and N is almost never right across datasets.
- Digits: no OTHER class, so a non-digit sign is refused only by the
  confidence gate.
- Data: no live webcam measurement; no Deaf participants in testing.
- Speed: about 20 fps, set by MediaPipe.
- Deployment: needs a database, a server and a webcam; no offline mode.
- Language: ASL only. No grammar, no continuous signing.

### 8.8 Summary

The system meets its main objectives and reports measured, signer-disjoint
results. Its strongest claim is completeness with honest limits, not a new
accuracy record.

## CHAPTER 9 — CONCLUSION & FUTURE WORK

### 9.1 Conclusion

This project built a two-way ASL web translator that runs on a CPU. MediaPipe
landmarks feed a small MLP for letters and digits, a window model for J and Z,
and a CNN + BiGRU for 48 words. The system handles live camera, photo, video,
text to sign, text to speech, accounts, history, practice quizzes and an admin
dashboard. On held-out data it scores 68.7% for letters, 85.7% for digits and
64.9% for words. The project also shows where the models fail: letters N, M
and T, digits 6, 2 and 1, and a few words. Those limits are reported, not
hidden.

### 9.2 Achievement of Objectives

All seven objectives were met. The letter and digit models, the word model,
sign → text, text → sign, database history, accounts and admin dashboard all
run. The measured results are in Chapter 7 and mapped to each objective in 8.4.

### 9.3 Limitations

- 48 words, 26 letters and 10 digits; no continuous signing or ASL grammar.
- Weak letters (N, M, T, C, Q, G), weak digits (6, 2, 1) and weak words
  (thanks, love, friend, no, happy, hello).
- Offline evaluation only. No live webcam study and no UAT with Deaf users.
- About 20 fps, limited by MediaPipe on a CPU.
- Needs a server, a database and a webcam; no offline mode.

### 9.4 Future Work

- Add more words and more signers, especially for the weak words.
- Test with Deaf and hard-of-hearing users and collect their feedback.
- Add continuous signing support and simple ASL grammar.
- Improve the live path: stronger framing hints, better refusal for unknown
  signs.
- Package the system for one-click deployment and an offline demo mode.

## REFERENCES

Desai, A., Berger, L., Minakov, F. O., Milan, V., Singh, C., Pumphrey, K.,
Ladner, R. E., Daumé, H., III, Lu, A. X., Caselli, N., & Bragg, D. (2023). ASL
Citizen: A community-sourced dataset for advancing isolated sign language
recognition. *Advances in Neural Information Processing Systems 36 (Datasets
and Benchmarks Track)*. https://arxiv.org/abs/2304.05934

Google. (2022). *Google — Isolated Sign Language Recognition* [Kaggle
competition]. https://www.kaggle.com/competitions/asl-signs

Li, D., Rodriguez, C., Yu, X., & Li, H. (2020). Word-level deep sign language
recognition from video: A new large-scale dataset and methods comparison.
*Proceedings of the IEEE/CVF Winter Conference on Applications of Computer
Vision (WACV)*, 1459–1469. https://arxiv.org/abs/1910.11006

Starner, T., Forbes, S., So, M., Martin, D. R., Sridhar, R., Deshpande, G.,
Sepah, S., Shahryar, S., Bhardwaj, K., Kwok, T., Sehgal, D., Hassan, S.,
Neubauer, B., Vempala, S., Tan, A., Heath, J., Kumar, U., Mosur, P., Hall, T.,
… Tanzer, G. (2023). PopSign ASL v1.0: An isolated American Sign Language dataset
collected via smartphones. *Advances in Neural Information Processing Systems 36
(Datasets and Benchmarks Track)*. https://doi.org/10.52202/075280-0011

Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., &
Grundmann, M. (2020). MediaPipe Hands: On-device real-time hand tracking.
*CVPR Workshop on Computer Vision for Augmented and Virtual Reality*.
https://arxiv.org/abs/2006.10214

Datasets: Kaggle `datamunge/sign-language-mnist`, `grassknoted/asl-alphabet`,
`mrgeislinger/asl-rgb-depth-fingerspelling-spelling-it-out`,
`danrasband/asl-alphabet-test` and `officialrushil/asl-alphabet-dataset`.

## APPENDICES

### Appendix A — User Guide & Additional Information

**Installation and setup**

1. Install Python 3.13 or newer. A webcam is needed for sign → text.
2. From the repository root: `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and fill the values: `DB_HOST`, `DB_USER`,
   `DB_PASS`, `DB_NAME`, `SECRET_KEY`, the `MAIL_*` keys and the optional
   Stripe and Pusher keys.
4. Place `ca.pem` for the database TLS connection (already in `Backend/`).
5. Run the SQL files in `db/migrations/` in order on an empty database.
6. Start the server: `cd Backend` then `python app.py`.
7. Open `http://127.0.0.1:5000/home`.

Troubleshooting: if the model API is off, check `/api/health`; if login fails,
check the database values in `.env`; to test translation without login, start
with `ASLT_TRANSLATION_NO_AUTH=1`.

**User guide**

1. Sign up, then enter the OTP sent to your email.
2. Open Translation. Choose Letters, Numbers or Words.
3. Press the round camera button and allow camera access.
4. Hold one sign steady. The result, confidence and top-3 predictions appear.
5. Use `space`, `back` and `clear` under the text bar. Press `Speak` to hear
   the text.
6. For text → sign, type a word or letter and press `Show signs`.
7. For a file, open the Upload tab and choose a photo or a video.
8. The practice page gives quizzes and a leaderboard. The profile page edits
   your data.

**Admin guide**

- Log in with an admin account and open `/admin-dashboard`.
- Users: search, view, ban, deactivate, reactivate, revoke sessions.
- Accuracy: models, evaluations, prediction logs, per-class results, and
  feedback on a wrong result.
- Quiz manager: create quizzes, questions, media and distractors.
- Materials: manage the sign media used by text → sign.
- Feedback and donations: read, reply, review.
- Cursor settings: add and activate effects.

### Appendix B — Technical Information & Project Links

**Database schema**

- Full schema and migrations: `db/migrations/001_schema.sql` to
  `005_model_class_accuracies.sql`.
- ER diagram: `Diagrams/ER/Signrest.png` and `Diagrams/ER/ER_Signrest.pdf`;
  SQL source: `Diagrams/ER/Signrest.sql`.

**API documentation**

The endpoint table is in Chapter 6 ("API Endpoint Documentation"). All routes
use JSON. Errors return `{"error": "<message>"}` with a 4xx or 5xx status.
User routes need a session cookie; admin routes also need `role = admin`.

**Project repository:** TODO (GitHub link)

**Demo video:** TODO (link)

**Team contributions:** TODO (name and task per member)
