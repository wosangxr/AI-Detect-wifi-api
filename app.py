"""รับภาพแคปหน้าจอ -> ระดับสัญญาณ (OpenCV) + ประเภทเครือข่าย (EasyOCR)

ใช้คู่กับเว็บ wifi-report-AI_V.2 ซึ่งเรียกผ่านตัวแปร OCR_SERVICE_URL
"""
import logging
import os
import re
import threading

import cv2
from flask import Flask, jsonify, request
from flask_cors import CORS

from signal_detector import crop_status_bar, decode_image, detect_level

logging.basicConfig(level=logging.INFO, format='[ocr] %(message)s')
log = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024

_reader = None
_reader_failed = False
_reader_lock = threading.Lock()


def get_reader():
    """โหลด EasyOCR ครั้งเดียว คืน None ถ้าใช้ไม่ได้ (ระบบยังนับขีดสัญญาณได้ตามปกติ)"""
    global _reader, _reader_failed
    with _reader_lock:
        if _reader is None and not _reader_failed:
            try:
                import easyocr
                _reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            except Exception as err:  # ไม่มีแพ็กเกจ หรือดาวน์โหลดโมเดลไม่ได้
                _reader_failed = True
                log.warning('EasyOCR ใช้ไม่ได้ จะไม่ระบุประเภทเครือข่าย: %s', err)
        return _reader


def read_text(image):
    reader = get_reader()
    if reader is None:
        return ''
    return ' '.join(reader.readtext(image, detail=0, paragraph=False))


def parse_network(text):
    text = text.upper()
    for label in ('5G', 'LTE', '4G', '3G'):
        if re.search(rf'(?<![A-Z0-9]){label}', text):
            return label
    # OCR มักอ่าน 4G เป็น 46 และ 5G เป็น 56 แต่ต้องไม่ใช่นาฬิกา (10:46) หรือแบต (56%)
    misread = re.search(r'(?<![\d:.])([345])6(?![\d:.%])', text)
    return f'{misread.group(1)}G' if misread else 'unknown'


@app.get('/api/health')
def health():
    return jsonify(status='ok')


@app.post('/api/analyze')
def analyze():
    file = request.files.get('image')
    if file is None:
        return jsonify(success=False, error='ไม่พบไฟล์ภาพ'), 400

    try:
        img = decode_image(file.read())
    except cv2.error:
        img = None
    if img is None:
        return jsonify(success=False, error='ไม่สามารถอ่านไฟล์ภาพนี้ได้')

    level = detect_level(img)
    log.info('image=%dx%d level=%d', img.shape[1], img.shape[0], level)
    if level == 0:
        return jsonify(success=False, error='ไม่พบขีดสัญญาณในภาพ กรุณาเลือกระดับสัญญาณเอง')

    text = read_text(crop_status_bar(img))
    return jsonify(success=True, signal_strength=level, network=parse_network(text),
                   ai_method='EasyOCR + OpenCV')


if __name__ == '__main__':
    from waitress import serve

    get_reader()  # โหลดโมเดลให้เสร็จก่อนเปิดรับงาน คำขอแรกจะได้ไม่ช้า
    port = int(os.environ.get('PORT', 5000))
    log.info('listening on port %d', port)
    serve(app, host='0.0.0.0', port=port, threads=4)
