FROM python:3.11-slim

WORKDIR /app

# PyTorch แบบ CPU ก่อน ไม่อย่างนั้น easyocr จะดึงชุด CUDA หลาย GB มาด้วย
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# โหลดโมเดลไว้ใน image ตั้งแต่ตอน build จะได้ไม่ต้องโหลดตอนรัน
ENV EASYOCR_MODULE_PATH=/app/models
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"

COPY . .

# Google Cloud Run กำหนด PORT ให้เองตอนรัน
ENV PORT=5000
EXPOSE 5000

CMD ["python", "app.py"]
