import pandas as pd
import re
import nltk
import sys
import pickle
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

# 1. โหลดข้อมูล
df = pd.read_csv("train.txt", sep=";", names=["text", "label"], encoding="utf-8")

# 2. เตรียม stopwords และฟังก์ชัน clean
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['clean_text'] = df['text'].apply(clean_text)

# 3. TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']
sys.stdout.reconfigure(encoding='utf-8')

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. สร้างและฝึกโมเดล
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 6. วัดผลเบื้องต้น
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# ========================================================
# จุดที่แก้ไข: เซฟ Model และ Vectorizer ทันทีหลัง Train เสร็จ
# ========================================================
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("\n✅ [SUCCESS] model.pkl และ vectorizer.pkl ถูกสร้างแล้ว!")
# ========================================================

# 7. ทดสอบข้อความ (Optional - ถ้าไม่อยากทดสอบใน Terminal กด Ctrl+C ปิดได้เลย)
music_dict = {
    "joy": ["Happy - Pharrell Williams", "Best Day Of My Life", "Can't Stop The Feeling"],
    "sadness": ["Someone Like You - Adele", "Fix You - Coldplay", "Let Her Go"],
    "anger": ["Believer - Imagine Dragons", "Stronger - Kanye West", "Numb"],
    "fear": ["Weightless - Marconi Union", "River Flows In You", "Lofi Chill Mix"],
    "love": ["Perfect - Ed Sheeran", "All Of Me - John Legend", "Until I Found You"],
    "surprise": ["Uptown Funk - Bruno Mars", "Shake It Off", "Firework"]
}

print("\n--- เริ่มโหมดทดสอบ (พิมพ์ exit เพื่อออก) ---")
while True:
    user_input = input("Enter text: ")
    if user_input.lower() == "exit":
        break

    cleaned = clean_text(user_input)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    print("Predicted emotion:", prediction)
    if prediction in music_dict:
        print("Recommended songs:", music_dict[prediction])
    print("-" * 30)