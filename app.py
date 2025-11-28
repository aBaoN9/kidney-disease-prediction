import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import xgboost # Đảm bảo import thư viện nếu mô hình sử dụng các đối tượng riêng của XGBoost

# -----------------------------------------------------------
# 1. TẢI MÔ HÌNH VÀ PIPELINE
# -----------------------------------------------------------
# Tải mô hình XGBoost đã lưu
try:
    # Sử dụng joblib vì đây là cách bạn đã lưu mô hình (dựa trên tên file .pkl)
    model = joblib.load("xgboost_kidney.pkl") 
    print(">>> Tải mô hình 'xgboost_kidney.pkl' thành công.")
except Exception as e:
    print(f">>> LỖI: Không thể tải mô hình: {e}")
    # Thoát nếu không tải được mô hình
    exit()

# -----------------------------------------------------------
# 2. ĐỊNH NGHĨA CẤU TRÚC DỮ LIỆU ĐẦU VÀO
# -----------------------------------------------------------
# CẢNH BÁO: Bạn cần thay thế các trường (field) và kiểu dữ liệu
# chính xác theo các feature mà mô hình của bạn đã được huấn luyện.
# Đây là ví dụ dựa trên các đặc trưng phổ biến của Bệnh Thận Mạn (CKD).

class KidneyFeatures(BaseModel):
    age: int
    bp: float # huyết áp (blood pressure)
    sg: float # trọng lượng riêng (specific gravity)
    al: float # albumin
    su: float # sugar
    rbc: int  # hồng cầu
    pc: int   # tế bào mủ
    bgr: float # glucose máu ngẫu nhiên (blood glucose random)
    bu: float # urea máu (blood urea)
    sc: float # creatinine huyết thanh (serum creatinine)
    sod: float # natri
    pot: float # kali
    hemo: float # hemoglobin
    wbcc: float # số lượng bạch cầu (white blood cell count)
    rbcc: float # số lượng hồng cầu (red blood cell count)
    htn: int # tăng huyết áp (hypertension) - 0 hoặc 1
    dm: int  # tiểu đường (diabetes mellitus) - 0 hoặc 1
    cad: int # bệnh động mạch vành (coronary artery disease) - 0 hoặc 1
    pe: int  # phù nề (pedal edema) - 0 hoặc 1
    ane: int # thiếu máu (anemia) - 0 hoặc 1

# -----------------------------------------------------------
# 3. KHỞI TẠO ỨNG DỤNG VÀ ENDPOINT DỰ ĐOÁN
# -----------------------------------------------------------
app = FastAPI()

@app.get("/")
def home():
    """Endpoint kiểm tra trạng thái hoạt động."""
    return {"status": "OK", "model_loaded": "xgboost_kidney.pkl"}

@app.post("/predict")
def predict_ckd(data: KidneyFeatures):
    """Endpoint nhận dữ liệu và trả về kết quả dự đoán."""
    try:
        # Chuyển đổi dữ liệu JSON thành DataFrame
        input_data = data.dict()
        input_df = pd.DataFrame([input_data])
        
        # Đảm bảo thứ tự cột (column order) phải giống hệt lúc huấn luyện
        # Nếu mô hình của bạn có pipeline, hãy áp dụng pipeline trước khi predict
        
        # Dự đoán
        # Kết quả sẽ là 0 (Không CKD) hoặc 1 (Có CKD)
        prediction = model.predict(input_df)[0]
        
        # Tính xác suất (rất hữu ích cho các bài toán phân loại)
        # Nếu mô hình của bạn đã được đóng gói bằng sklearn/joblib
        if hasattr(model, 'predict_proba'):
             probability = model.predict_proba(input_df)[0][1] # Xác suất bị bệnh (lớp 1)
        else:
             probability = "N/A" # Nếu model không hỗ trợ predict_proba

        result = "Bệnh Thận Mạn (CKD)" if prediction == 1 else "Bình Thường (Non-CKD)"
        
        return {
            "prediction_class": int(prediction),
            "result_label": result,
            "probability_ckd": probability
        }
    
    except Exception as e:
        return {"error": str(e), "message": "Lỗi trong quá trình dự đoán."}

# Nếu bạn chạy cục bộ, dùng lệnh: uvicorn app:app --reload
# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)