# Sử dụng base image Python nhẹ
FROM python:3.10-slim

# Đặt thư mục làm việc trong container
WORKDIR /app

# Sao chép các file cần thiết
COPY requirements.txt .
COPY xgboost_kidney.pkl .
COPY app.py .

# Cài đặt các dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Thiết lập cổng mà FastAPI sẽ chạy (Render sẽ tự động ánh xạ)
EXPOSE 10000

# Lệnh khởi động server
# Chúng ta dùng uvicorn để chạy app.py (app) trên cổng 10000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "10000"]