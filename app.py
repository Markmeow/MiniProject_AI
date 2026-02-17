from flask import Flask, render_template, request, redirect, url_for, flash
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import re
import sqlite3
import random
from datetime import datetime
import os

app = Flask(__name__)
app.secret_key = "emotion_music_ai_secret_key"

# ==========================
# Login Manager
# ==========================
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# ==========================
# Database Setup
# ==========================
def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn


def create_tables():

    conn = get_db()

    conn.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        email TEXT UNIQUE,
        password TEXT
    )
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS mood_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        text TEXT,
        emotion TEXT,
        confidence REAL,
        intensity INTEGER DEFAULT 5,
        date TEXT
    )
    """)

    conn.commit()
    conn.close()


create_tables()

# ==========================
# User Class
# ==========================
class User(UserMixin):

    def __init__(self, id, username, email):

        self.id = id
        self.username = username
        self.email = email


@login_manager.user_loader
def load_user(user_id):

    conn = get_db()

    user = conn.execute(
        "SELECT * FROM users WHERE id=?",
        (user_id,)
    ).fetchone()

    conn.close()

    if user:
        return User(user["id"], user["username"], user["email"])

    return None


# ==========================
# Load AI Model (Safe Mode)
# ==========================
model = None
vectorizer = None

if os.path.exists("model.pkl") and os.path.exists("vectorizer.pkl"):

    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

    print("AI model loaded successfully")

else:

    print("Running in DEMO MODE (no model.pkl)")


# ==========================
# Music Library
# ==========================
music_match = {
    "joy": [
        {"name": "Happy - Pharrell Williams"},
        {"name": "Good Time - Owl City"},
        {"name": "Dynamite - BTS"},
        {"name": "Uptown Funk - Bruno Mars"},
        {"name": "Can't Stop the Feeling! - Justin Timberlake"}, # เพิ่มใหม่
        {"name": "Best Day Of My Life - American Authors"}       # เพิ่มใหม่
    ],
    "sadness": [
        {"name": "Someone Like You - Adele"},
        {"name": "Fix You - Coldplay"},
        {"name": "Let Her Go - Passenger"},
        {"name": "Glimpse of Us - Joji"},                         # เพิ่มใหม่
        {"name": "Happier - Olivia Rodrigo"}                     # เพิ่มใหม่
    ],
    "anger": [
        {"name": "Numb - Linkin Park"},
        {"name": "Believer - Imagine Dragons"},
        {"name": "Lose Yourself - Eminem"},
        {"name": "Good 4 U - Olivia Rodrigo"},                   # เพิ่มใหม่
        {"name": "The Phoenix - Fall Out Boy"}                   # เพิ่มใหม่
    ],
    "love": [
        {"name": "Perfect - Ed Sheeran"},
        {"name": "All of Me - John Legend"},
        {"name": "Say You Won't Let Go - James Arthur"},         # เพิ่มใหม่
        {"name": "Lover - Taylor Swift"}                         # เพิ่มใหม่
    ],
    "fear": [
        {"name": "Creep - Radiohead"},
        {"name": "Mad World - Gary Jules"},
        {"name": "Bury a Friend - Billie Eilish"},               # เพิ่มใหม่
        {"name": "Nightcall - Kavinsky"}                         # เพิ่มใหม่
    ],
    "surprise": [
        {"name": "Shake It Off - Taylor Swift"},
        {"name": "Get Lucky - Daft Punk"},
        {"name": "Starboy - The Weeknd"},                         # เพิ่มใหม่
        {"name": "Blinding Lights - The Weeknd"}                 # เพิ่มใหม่
    ]
}

# ==========================
# Archetype
# ==========================
archetype_dict = {

    "joy": {
        "title": "Inspirational Leader",
        "desc": "คุณมีพลังบวกสูง"
    },

    "sadness": {
        "title": "Creative Philosopher",
        "desc": "คุณมีความคิดลึกซึ้ง"
    },

    "anger": {
        "title": "Determined Strategist",
        "desc": "คุณมีพลังสูง"
    },

    "love": {
        "title": "Empathetic Diplomat",
        "desc": "คุณเข้าใจผู้อื่น"
    },

    "fear": {
        "title": "Cautious Analyst",
        "desc": "คุณระมัดระวัง"
    },

    "surprise": {
        "title": "Explorer",
        "desc": "คุณชอบสิ่งใหม่"
    }
}


# ==========================
# Clean Text
# ==========================
def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Zก-ฮ]", " ", text)

    return text


# ==========================
# Emotion Detection
# ==========================
def detect_emotion(text, intensity):
    cleaned = clean_text(text)
    
    if model and vectorizer:
        vectorized = vectorizer.transform([cleaned])
        proba = model.predict_proba(vectorized)[0]
        emotions = model.classes_
        
        # สร้างรายการ Probability ของทุกอารมณ์
        emotion_probs = list(zip(emotions, proba))
        
        # --- [จุดที่เพิ่มความสมบูรณ์ของการคำนวณ] ---
        # นำ Intensity มาเป็นตัวแปรในการคำนวณความมั่นใจ (Confidence)
        # สูตร: Confidence = (Max Proba * 0.7) + (Intensity/10 * 0.3)
        # วิธีนี้จะทำให้ความมั่นใจของ AI แปรผันตามความรู้สึกที่ผู้ใช้ระบุมาด้วย
        primary = emotions[proba.argmax()]
        raw_confidence = proba.max()
        weighted_confidence = round(((raw_confidence * 0.7) + (intensity / 10 * 0.3)) * 100, 2)
        
        # จัดเรียงลำดับอารมณ์ตามความน่าจะเป็น
        emotion_probs.sort(key=lambda x: x[1], reverse=True)
        
        return primary, weighted_confidence, emotion_probs
    else:
        # DEMO MODE พร้อม Logic จำลอง
        emotions = ["joy", "sadness", "anger", "love", "fear", "surprise"]
        primary = random.choice(emotions)
        # ในโหมด Demo ก็ให้ Intensity มีผลต่อค่าเลขที่สุ่มออกมา
        confidence = round(random.uniform(60, 85) + (intensity * 1.5), 2)
        confidence = min(confidence, 99.9) # ไม่ให้เกิน 100
        
        fake_probs = [(primary, confidence/100)]
        for e in emotions:
            if e != primary:
                fake_probs.append((e, (1 - confidence/100) / 5))
                
        return primary, confidence, fake_probs


# ==========================
# Routes
# ==========================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get("username")

        email = request.form.get("email")

        password = request.form.get("password")

        password_hash = generate_password_hash(password)

        conn = get_db()

        try:

            conn.execute(
                "INSERT INTO users (username,email,password) VALUES (?,?,?)",
                (username, email, password_hash)
            )

            conn.commit()

            flash("Register success")

            return redirect(url_for("login"))

        except:

            flash("User already exists")

        finally:

            conn.close()

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email")

        password = request.form.get("password")

        conn = get_db()

        user = conn.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            login_user(User(
                user["id"],
                user["username"],
                user["email"]
            ))

            return redirect(url_for("index"))

        flash("Invalid login")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():

    logout_user()

    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    if request.method == "GET":
        return render_template(
            "index.html",
            username=current_user.username,
            intensity=5
        )

    text = request.form.get("text")
    intensity = int(request.form.get("intensity", 5))

    # 1. คำนวณอารมณ์และค่าความมั่นใจแบบถ่วงน้ำหนัก (Weighted Confidence)
    primary, confidence, emotion_probs = detect_emotion(text, intensity)

    # 2. คัดเลือกเพลงตามระดับ Intensity (เพลงเบา -> เพลงเข้มข้น)
    all_possible_songs = music_match.get(primary, [])
    total_songs = len(all_possible_songs)
    
    if total_songs > 0:
        if intensity <= 3:
            # อารมณ์เบาๆ: เลือกเพลง 2 ลำดับแรกใน List (มักเป็นเพลงฟังสบาย)
            songs = all_possible_songs[:2]
        elif intensity >= 8:
            # อารมณ์รุนแรง: เลือกเพลง 2 ลำดับสุดท้าย (มักเป็นเพลงที่มีพลังงานสูง)
            songs = all_possible_songs[-2:]
        else:
            # อารมณ์ปานกลาง: สุ่มเลือกเพลงจากใน List
            songs = random.sample(all_possible_songs, min(3, total_songs))
    else:
        songs = []

    # 3. จัดการข้อมูล Recovery (เพลงเพื่อปรับอารมณ์ให้ดีขึ้น)
    # ถ้าอารมณ์เป็นลบ จะแนะนำเพลงจากหมวด 'joy' เพิ่มเติม
    recovery_songs = []
    if primary in ["sadness", "anger", "fear"]:
        recovery_songs = random.sample(music_match.get("joy", []), 2)

    # 4. บันทึกลง Database
    conn = get_db()
    conn.execute(
        """
        INSERT INTO mood_history
        (user_id, text, emotion, confidence, intensity, date)
        VALUES (?,?,?,?,?,?)
        """,
        (
            current_user.id,
            text,
            primary,
            confidence,
            intensity,
            datetime.now().strftime("%Y-%m-%d %H:%M")
        )
    )
    conn.commit()
    conn.close()

    return render_template(
        "index.html",
        username=current_user.username,
        emotion=primary,
        confidence=confidence,
        intensity=intensity,
        songs_match=songs,
        songs_recovery=recovery_songs, # ส่งลิสต์เพลงปรับอารมณ์ไปด้วย
        personality_info=archetype_dict.get(primary, {}).get("title"),
        quote=archetype_dict.get(primary, {}).get("desc"),
        emotion_probs=emotion_probs
    )


@app.route("/dashboard")
@login_required
def dashboard():
    conn = get_db()
    
    # 1. เตรียมข้อมูลสำหรับ Bar Chart (Emotion Distribution)
    emotion_stats = conn.execute(
        "SELECT emotion, COUNT(*) as count FROM mood_history WHERE user_id=? GROUP BY emotion",
        (current_user.id,)
    ).fetchall()
    
    labels_bar = [row["emotion"] for row in emotion_stats]
    values_bar = [row["count"] for row in emotion_stats]

    # 2. เตรียมข้อมูลสำหรับ Line Chart (Intensity Trend)
    # ดึงข้อมูล 10 ครั้งล่าสุดมาแสดงแนวโน้ม
    trend_stats = conn.execute(
        "SELECT date, intensity FROM mood_history WHERE user_id=? ORDER BY id DESC LIMIT 10",
        (current_user.id,)
    ).fetchall()
    
    # กลับด้านข้อมูลเพื่อให้วันที่เก่าอยู่ซ้าย วันที่ใหม่อยู่ขวา
    trend_stats.reverse()
    labels_line = [row["date"] for row in trend_stats]
    values_line = [row["intensity"] for row in trend_stats]

    conn.close()

    return render_template(
        "dashboard.html",
        labels_bar=labels_bar,
        values_bar=values_bar,
        labels_line=labels_line,
        values_line=values_line
    )


@app.route("/history")
@login_required
def history():

    conn = get_db()

    history_data = conn.execute(

        """
        SELECT *
        FROM mood_history
        WHERE user_id=?
        ORDER BY id DESC
        """,

        (current_user.id,)

    ).fetchall()

    conn.close()

    return render_template("history.html", history=history_data)


@app.route("/profile")
@login_required
def profile():

    conn = get_db()

    total = conn.execute(

        """
        SELECT COUNT(*)
        FROM mood_history
        WHERE user_id=?
        """,

        (current_user.id,)

    ).fetchone()[0]

    conn.close()

    return render_template(

        "profile.html",

        username=current_user.username,

        email=current_user.email,

        total=total

    )


# ==========================
# RUN
# ==========================
if __name__ == "__main__":
    app.run()
