# 🤖 EmotionAI — AI Emotion Detection Robot

A full-stack, database-connected **AI Emotion Detection Robot** built with **Python, Streamlit, OpenCV, FER, TensorFlow, Plotly, pyttsx3, and MongoDB Atlas**.

EmotionAI upgrades the original webcam emotion detector into a multi-user SaaS web application featuring Argon2-secured authentication, private user dashboards, persistent cloud detection history, interactive Plotly analytics, and profile management.

---

## 🚀 Features

- **Secure Authentication**: Email & password registration and login with **Argon2** hashing, email validation, password strength checks, uniform login error responses, and sliding-window login rate limiting.
- **MongoDB Atlas Integration**: Persistent cloud storage using PyMongo connection pooling, UTC timestamps, ObjectId identifiers, and automatic index creation.
- **Strict User Isolation**: Every query, update, and deletion is scoped to the authenticated user's `user_id`—users can never view, modify, or delete another user's records.
- **FER Multi-Face Emotion Detection Studio**:
  - Preserved OpenCV + `FER(mtcnn=False)` pipeline with Keras 3 tensor-shape patch and automatic `MTCNN` fallback.
  - Supports webcam capture and validated image uploads (`.jpg`, `.jpeg`, `.png`, `.webp`).
  - Independent detection of multiple faces in one frame with temporary `Face 1`, `Face 2`, ... labels, emotion-colored bounding boxes, and separate per-face result cards.
  - Saves one session document containing all detected faces without storing original images.
  - Optional offline voice responses via `pyttsx3`.
- **AI Emotion Assistant**:
  - Interactive session chat interface grounded in your latest single- or multi-face detection results.
  - Supports `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY` via Streamlit secrets or environment variables, plus an explicit **Offline Informational Guide** when no API key is configured.
  - Enforces strict privacy (no PII sent to external LLMs, isolated per-user session chats) and safety guardrails (non-clinical, non-diagnostic).
- **Daily / Weekly / Monthly Emotion Reports**:
  - Filter by Daily, Weekly, Monthly, or Custom Date Range with interactive Plotly pie, bar, line trend, and emotion comparison charts.
  - Accurate session vs face counting (never double-counting multi-face sessions) with **CSV** and **PDF** exports.
- **Achievements & Badges**:
  - Automatic MongoDB-backed badge evaluation across 8 milestones (First Detection, Emotion Explorer, Emotion Expert, Emotion Master, Happy Discovery, Seven Emotion Explorer, Multi-Face Explorer, Consistent User) with progress bars and duplicate-proof unlocks.
- **Personalized Dashboard**: KPI cards (Total Scans, Happy Detections, Sad Detections, Most Frequent Emotion, Average Confidence) and recent activity feed.
- **Permanent Emotion History**: Filter by emotion and date range, inspect full 7-emotion score breakdowns, delete individual records, or clear personal history with confirmation.
- **Interactive Analytics**: Dark-themed Plotly charts for emotion frequency, distribution, average confidence by emotion, and detection activity over time.
- **User Profile & Preferences**: Update full name, manage voice/MTCNN toggles, verify MongoDB health, and sign out cleanly.

---

## 🧠 Technology Stack

- **Frontend & App Framework**: Streamlit (`1.57.0`), Custom CSS, Plotly
- **Computer Vision & AI**: OpenCV (`4.10.0.84`), FER (`22.4.0`), TensorFlow (`2.21.0`), Keras (`3.14.1`), MTCNN (`1.0.0`), NumPy (`1.26.4`), Pillow (`12.3.0`)
- **Database**: MongoDB Atlas, PyMongo, dnspython
- **Security**: Argon2 (`argon2-cffi`), `email-validator`, Streamlit Secrets
- **Voice Output**: `pyttsx3` (`2.99`)
- **Testing**: `pytest`

---

## 📂 Project Architecture

```text
ai-emotion-detection-robot/
│
├── app.py                        # Main Streamlit entrypoint, sidebar & auth router
├── requirements.txt              # Pinned/compatible dependencies
├── README.md                     # Documentation
├── .gitignore                    # Excludes secrets, caches, and backups
│
├── .streamlit/
│   ├── config.toml               # Dark theme & disabled default multipage sidebar
│   └── secrets.toml.example      # Template for MongoDB Atlas credentials
│
├── auth/
│   ├── __init__.py
│   ├── login.py                  # Login form & credential verification
│   ├── signup.py                 # Account registration & validation
│   ├── security.py               # Argon2 hashing, validation & rate limiting
│   └── session.py                # Server-side session guards & logout cleanup
│
├── database/
│   ├── __init__.py
│   ├── connection.py             # Pooled MongoClient, ping & index initialization
│   ├── users.py                  # Users collection CRUD
│   ├── history.py                # Emotion history CRUD, dashboard & analytics queries
│   └── settings.py               # Per-user voice/MTCNN preferences
│
├── pages/
│   ├── __init__.py
│   ├── dashboard.py              # User KPIs & recent activity
│   ├── emotion_detection.py      # FER camera capture, detection & DB persistence
│   ├── history.py                # Filterable history table & record deletion
│   ├── analytics.py              # Plotly emotion analytics charts
│   └── profile.py                # Account details, name update & preferences
│
├── utils/
│   ├── __init__.py
│   ├── emotion_detector.py       # FER + Keras 3 patch + MTCNN fallback + annotation
│   ├── voice.py                  # Safe pyttsx3 TTS wrapper
│   └── helpers.py                # Image hashing, timestamps & color palette
│
├── ui/
│   ├── __init__.py
│   └── styles.py                 # Reusable HTML/CSS SaaS header & KPI card helpers
│
├── assets/
│   └── style.css                 # Dark navy/purple/cyan theme stylesheet
│
├── scratch/
│   └── test_fer.py               # Original FER sanity check script
│
└── tests/
    └── test_app_suite.py         # Automated unit & integration tests
```

---

## 🗄️ MongoDB Atlas Setup

### 1. Create a Cluster
1. Sign in to [MongoDB Atlas](https://www.mongodb.com/atlas).
2. Create a free **M0** (or dedicated) cluster.

### 2. Configure a Least-Privilege Database User
1. Go to **Database Access** → **Add New Database User**.
2. Choose **Password** authentication.
3. Grant **Read and write to any database** (or restrict specifically to the `emotion_robot` database) rather than organization/admin privileges.
4. Save the username and strong password.

### 3. Configure Network Access
1. Go to **Network Access** → **Add IP Address**.
2. Add your current public IP address (recommended for security), or `0.0.0.0/0` only if deploying to a cloud platform with dynamic IPs.

### 4. Obtain Your Connection String
1. Go to **Database** → **Connect** → **Drivers** (Python `3.11+`).
2. Copy the SRV connection string:
   ```text
   mongodb+srv://<username>:<password>@<cluster-url>/?retryWrites=true&w=majority
   ```
   *(URL-encode any special characters in your password.)*

---

## ⚙️ Python Environment & Installation

Python **3.11** is the recommended baseline.

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 🔐 Streamlit Secrets Configuration

1. Copy the template file:
   ```bash
   # Windows PowerShell
   Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
2. Edit `.streamlit/secrets.toml` and enter your real MongoDB Atlas URI:
   ```toml
   MONGODB_URI = "mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority"
   MONGODB_DATABASE = "emotion_robot"
   ```
3. **Never commit `.streamlit/secrets.toml`** to Git. It is already listed in `.gitignore`.

---

## ▶️ Running the Application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## 🔄 Workflows

### Authentication Workflow
1. Unauthenticated visitors land on **Sign In** (or switch to **Create Account**).
2. Signup validates full name, email syntax, password strength (`>= 8` chars with letters + numbers), and confirmation match, then hashes the password with **Argon2** before storing the user in `users`.
3. Login checks the sliding-window rate limiter, verifies the Argon2 hash, updates `last_login_at`, and initializes the server-side Streamlit session.
4. Every protected page calls `require_authentication(db)` before rendering. Logging out clears all sensitive session keys.

### Emotion Detection Workflow
1. Capture a photo via `st.camera_input`.
2. OpenCV decodes the image into BGR format.
3. `FER(mtcnn=False)` (with the Keras 3 4D-tensor patch) detects faces and 7 emotion probabilities; if no face is found and MTCNN fallback is enabled, `FER(mtcnn=True)` runs.
4. Green/cyan bounding boxes and confidence labels are drawn on the frame.
5. `analyze_expression()` classifies the expression as *Strong Emotion*, *Neutral/Calm*, *Mixed Expression*, or *Uncertain Expression*.
6. A SHA-256 hash of the captured image prevents duplicate MongoDB inserts when Streamlit reruns on the same snapshot.
7. Each detected face is inserted into `emotion_history` with the logged-in user's `user_id`, and `pyttsx3` optionally speaks a supportive message.

> **Disclaimer**: Facial expression analysis provides probabilistic visual estimates and does not establish a person's true internal emotional state.

---

## 🗃️ Database Collections (`emotion_robot`)

| Collection | Purpose | Key Indexes |
|---|---|---|
| `users` | User accounts (`full_name`, `email`, `password_hash`, `created_at`, `updated_at`, `last_login_at`) | Unique index on `email` |
| `emotion_history` | Detection sessions (`_id`, `user_id`, `session_id`, `detection_type`, `detected_at`, `total_faces`, `faces`, `created_at`) | Compound indexes on `(user_id, created_at DESC)`, `(user_id, detected_at DESC)`, `(user_id, emotion, created_at DESC)`, and `session_id` |
| `user_achievements` | Unlocked badges (`user_id`, `achievement_id`, `unlocked_at`, `metadata`) | Unique compound index on `(user_id, achievement_id)` and `(user_id, unlocked_at DESC)` |
| `user_settings` | Per-user preferences (`user_id`, `voice_enabled`, `mtcnn_fallback_enabled`, `share_recent_summary_with_ai`, `default_report_period`, `updated_at`) | Unique index on `user_id` |

---

## 🛡️ Security Checklist

- Passwords hashed exclusively with **Argon2id** (`argon2-cffi`).
- MongoDB URI stored strictly in `.streamlit/secrets.toml` (excluded by `.gitignore`).
- Credentials and connection strings are never printed to logs or shown in UI errors.
- Uniform `"Invalid email or password."` error message prevents account enumeration.
- Sliding-window rate limiting throttles repeated failed login attempts.
- User-supplied display values are HTML-escaped before rendering in custom HTML blocks.
- All database reads, analytics aggregations, updates, and deletes filter by the authenticated `user_id`.

---

## 🧪 Running Automated Tests

```bash
pytest -v
```

*(Note: Database unit tests run against an in-memory MongoDB test double when no live Atlas secret is configured; live Atlas connectivity can be tested once `.streamlit/secrets.toml` is populated.)*

---

## 🛠️ Troubleshooting

- **"MongoDB connection is not configured"**: Ensure `.streamlit/secrets.toml` exists and replaces `YOUR_MONGODB_ATLAS_CONNECTION_STRING` with your actual Atlas SRV URI.
- **MongoDB connection timeout**: Verify your current IP address is allowlisted in Atlas **Network Access** and that special characters in the password are URL-encoded.
- **TensorFlow / Keras shape error**: Kept resolved via the `_apply_keras3_patch` wrapper in `utils/emotion_detector.py`. Keep `numpy==1.26.4`, `opencv-python==4.10.0.84`, and `fer==22.4.0`.
- **Webcam not working**: Allow camera access in your browser settings and ensure no other application is locking the webcam.
- **Voice not playing**: `pyttsx3` uses OS speech drivers (`SAPI5` on Windows); in headless/cloud servers without audio hardware, the app safely skips TTS without crashing.

---

## ☁️ Deployment Instructions (Streamlit Community Cloud)

1. Push your repository to GitHub (verify `.streamlit/secrets.toml` is **not** tracked).
2. In **Streamlit Community Cloud**, create a new app pointing to `app.py` with **Python 3.11**.
3. Open **App Settings → Secrets** and paste your `MONGODB_URI` and `MONGODB_DATABASE`.
4. Ensure your MongoDB Atlas Network Access permits Streamlit Cloud egress IPs.
5. Note that `pyttsx3` server-side audio is unavailable on headless cloud containers; the app handles this gracefully.

---

## 👨‍💻 Author

**Sujan Kakadiya**
