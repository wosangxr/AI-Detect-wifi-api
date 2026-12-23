"""นับขีดสัญญาณจากภาพแคปหน้าจอด้วย OpenCV (ไม่ต้องใช้โมเดล AI)

หลักการ: ขีดสัญญาณคือแท่งแนวตั้ง 4-5 แท่งที่กว้างเท่ากัน ฐานตรงกัน และสูงขึ้นเรื่อย ๆ
ขีดที่ "ติด" จะตัดกับพื้นหลังชัดกว่าขีดที่ "ดับ" เสมอ ไม่ว่าจะเป็นธีมมืดหรือสว่าง
จึงวัดจากความต่างกับพื้นหลัง ไม่ใช่จากความสว่างตรง ๆ
"""
from dataclasses import dataclass

import cv2
import numpy as np

MAX_LEVEL = 4                 # หน้าเว็บใช้สเกล 1-4
WORK_WIDTH = 2400             # ขยายภาพเล็กให้ช่องว่างระหว่างขีดแยกออกจากกัน
CONTRAST_STEPS = (10, 16, 24, 36, 54, 80)
FILLED_RATIO = 0.62           # ขีดที่ติดต้องตัดกับพื้นหลังอย่างน้อย 62% ของขีดที่ชัดที่สุด


@dataclass(frozen=True)
class Bar:
    x: int
    y: int
    w: int
    h: int

    @property
    def bottom(self):
        return self.y + self.h

    @property
    def right(self):
        return self.x + self.w


def decode_image(image_bytes):
    return cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)


def crop_status_bar(img, ratio=0.08):
    """ตัดเฉพาะแถบสถานะด้านบน ถ้าผู้ใช้ครอปมาแล้ว (ภาพแนวนอนแบน ๆ) ใช้ทั้งภาพ"""
    h, w = img.shape[:2]
    if h < w * 0.4:
        return img
    return img[: min(h, max(int(h * ratio), 40))]


def detect_level(img):
    """คืนระดับสัญญาณ 1-4 หรือ 0 ถ้าหาขีดไม่พบ"""
    for ratio in (0.08, 0.15):
        level = count_bars(crop_status_bar(img, ratio))
        if level:
            return level
    return 0


def count_bars(region):
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    scale = min(max(WORK_WIDTH / gray.shape[1], 1.0), 6.0)
    # แถบที่ครอปมาแคบมากไม่ต้องขยายจนเกินจำเป็น
    if gray.shape[0] * scale > 700:
        scale = max(700 / gray.shape[0], 1.0)
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    kernel = max(31, int(gray.shape[0] * 0.5)) | 1
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    background = cv2.medianBlur(small, min(max(kernel // 4, 3) | 1, 255))
    background = cv2.resize(background, (gray.shape[1], gray.shape[0]))
    signed = gray.astype(np.int16) - background.astype(np.int16)

    best = None
    for polarity in (1, -1):          # ไอคอนสว่างบนพื้นมืด / ไอคอนมืดบนพื้นสว่าง
        contrast = np.clip(signed * polarity, 0, 255).astype(np.uint8)
        for step in CONTRAST_STEPS:
            _, binary = cv2.threshold(contrast, step, 255, cv2.THRESH_BINARY)
            for group in _find_groups(_find_bars(binary)):
                score = _score(group)
                if best is None or score > best[0]:
                    best = (score, group, contrast)

    if best is None:
        return 0
    return _count_filled(best[1], best[2])


def _find_bars(binary):
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    bars = []
    for x, y, w, h, area in stats[1:count]:
        if w < 4 or h < 6 or h > binary.shape[0] * 0.7:
            continue
        if not 0.5 <= h / w <= 7:
            continue
        if area < 0.75 * w * h:       # ต้องเป็นแท่งทึบ ตัดตัวอักษรทิ้ง
            continue
        bars.append(Bar(int(x), int(y), int(w), int(h)))
    return sorted(bars, key=lambda b: b.x)


def _find_groups(bars):
    for start in range(len(bars)):
        group = [bars[start]]
        for bar in bars[start + 1:]:
            if len(group) == 5 or bar.x - group[-1].right > group[-1].w * 1.6:
                break
            if _continues(group, bar):
                group.append(bar)
        if len(group) >= 4 and group[-1].h >= group[0].h * 1.6:
            yield group


def _continues(group, bar):
    first, prev = group[0], group[-1]
    if bar.x <= prev.right:
        return False
    if abs(bar.w - first.w) > max(2, first.w * 0.35):
        return False
    if abs(bar.bottom - prev.bottom) > max(2, bar.h * 0.12):
        return False
    return bar.h > prev.h * 1.05


def _score(group):
    """ยิ่งระยะห่างและความสูงเพิ่มขึ้นสม่ำเสมอ ยิ่งน่าจะเป็นขีดสัญญาณจริง"""
    gaps = np.diff([b.x for b in group])
    rises = np.diff([b.h for b in group])
    irregular = np.std(gaps) / np.mean(gaps) + 0.5 * np.std(rises) / np.mean(rises)
    return len(group) - irregular


def _count_filled(group, contrast):
    levels = []
    for b in group:
        px, py = max(b.w // 4, 1), max(b.h // 4, 1)
        levels.append(float(np.median(contrast[b.y + py: b.bottom - py, b.x + px: b.right - px])))
    strongest = max(levels)

    # ทุกขีดจางเท่ากันหมดเมื่อเทียบกับตัวหนังสือข้าง ๆ = ไม่มีสัญญาณ ไม่ใช่สัญญาณเต็ม
    row = contrast[group[-1].y: group[-1].bottom]
    if strongest < 0.55 * np.percentile(row, 99.5):
        return 1

    filled = 0
    for level in levels:              # ขีดติดเรียงจากซ้ายไปขวาเสมอ
        if level < strongest * FILLED_RATIO:
            break
        filled += 1
    if filled == 0:
        return 0
    return max(1, round(filled * MAX_LEVEL / len(group)))
