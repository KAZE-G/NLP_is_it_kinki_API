from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import jaconv  # 🚨 新增：加入你本機端使用的 jaconv 套件
from fastapi.middleware.cors import CORSMiddleware

# 建立 FastAPI 應用程式
app = FastAPI(title="關西腔辨識 API", description="判斷輸入的日文句子是否包含關西腔特徵")

# 🚨 跨來源資源共用 (CORS) 設定
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 啟動伺服器時，先載入模型
print("正在載入模型...")
model_data = joblib.load('./files/dialect_model.pkl')
model = model_data['model']
vectorizer = model_data['vectorizer']
threshold = model_data.get('threshold', 0.5)
print("模型載入完成！")

# 定義接收的資料格式
class TextInput(BaseModel):
    text: str

# 建立一個 POST 路由來處理預測請求
@app.post("/predict")
def predict_dialect(request: TextInput):
    raw_text = request.text
    
    # 1. 預處理：與你本機端相同，將片假名轉為平假名
    processed_text = jaconv.kata2hira(raw_text)
    
    # 2. 轉換成 TF-IDF 向量 (使用處理過後的文字)
    X_new = vectorizer.transform([processed_text])
    
    # 3. 讓模型預測機率 (預測為 1: 關西腔的機率)
    probs = model.predict_proba(X_new)[:, 1]
    kansai_prob = float(probs[0])
    
    # 4. 根據 Threshold 決定結果
    is_kansai = bool(kansai_prob >= threshold)
    
    # 5. 計算信心指數 (對齊你本機端的邏輯)
    confidence = kansai_prob if is_kansai else (1.0 - kansai_prob)
    label = "【關西方言】" if is_kansai else "【非關西方言】"
    
    # 6. 回傳 JSON 格式的結果給前端網頁
    return {
        "original_text": raw_text,
        "processed_text": processed_text,
        "is_kansai": is_kansai,
        "kansai_probability": round(kansai_prob, 4),
        "confidence_percent": round(confidence * 100, 1),
        "threshold": threshold,
        "message": label
    }

# 若要測試，可以在終端機執行: uvicorn api:app --reload