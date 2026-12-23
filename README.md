# AI Detect WiFi API

API อ่านระดับสัญญาณจากภาพแคปหน้าจอโทรศัพท์ ใช้คู่กับเว็บ [wifi-report-AI_V.2](https://github.com/wosangxr/wifi-report-AI_V.2)

- **OpenCV** นับขีดสัญญาณที่ติด ได้ทั้งธีมมืดและสว่าง
- **EasyOCR** อ่านประเภทเครือข่าย (3G / 4G / LTE / 5G)

> อ่านได้เฉพาะไอคอนแบบแท่งขีด 4-5 แท่ง ยังไม่รองรับไอคอนพัด Wi-Fi และไอคอนสามเหลี่ยมของ Android บางรุ่น กรณีนั้นจะตอบว่าไม่พบ ไม่เดาค่าให้

## API

`GET /api/health` → `{"status": "ok"}`

`POST /api/analyze` ส่งไฟล์ในช่อง `image` (ไม่เกิน 15 MB)

```json
{ "success": true, "signal_strength": 3, "network": "4G", "ai_method": "EasyOCR + OpenCV" }
```

- `signal_strength` คือ 1-4 เครื่องที่มี 5 ขีดจะถูกแปลงเป็นสเกล 4
- `network` เป็น `unknown` ถ้าอ่านไม่ออก
- ไม่พบขีดสัญญาณ: `{ "success": false, "error": "..." }`

## รัน

```bash
pip install -r requirements.txt
python app.py
```

หรือใช้ Docker

```bash
docker build -t ai-detect-wifi-api .
```

```bash
docker run -p 5000:5000 ai-detect-wifi-api
```

เปลี่ยนพอร์ตด้วยตัวแปร `PORT` เมื่อ deploy แล้วให้ตั้ง `OCR_SERVICE_URL` ที่ฝั่งเว็บเป็น URL ของ service นี้

## ทดสอบ

```bash
pip install pytest && python -m pytest tests
```
