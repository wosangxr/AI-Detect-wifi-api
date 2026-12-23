import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import signal_detector as sd  # noqa: E402

FIXTURES = Path(__file__).parent / 'fixtures'


def phone_screenshot(filled, total=4, dark=True, unit=3, dim=0.35):
    """จำลองภาพแคปหน้าจอโทรศัพท์ทั้งจอ พร้อมนาฬิกา ป้าย 5G และแบตเตอรี่"""
    bg, fg = (20, 245) if dark else (250, 10)
    w, h = 390 * unit, 844 * unit
    img = np.full((h, w, 3), bg, np.uint8)
    base = 32 * unit
    x = 290 * unit
    for i in range(total):
        bar_h = int((4 + i * 2.6) * unit)
        value = fg if i < filled else int(bg + (fg - bg) * dim)
        cv2.rectangle(img, (x, base - bar_h), (x + 3 * unit - 1, base - 1), (value,) * 3, -1)
        x += int(4.7 * unit)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, '10:46', (35 * unit, base), font, 0.45 * unit, (fg,) * 3, unit)
    cv2.putText(img, '5G', (x + 3 * unit, base), font, 0.4 * unit, (fg,) * 3, unit)
    cv2.rectangle(img, (345 * unit, base - 11 * unit), (368 * unit, base), (fg,) * 3, unit)
    cv2.putText(img, 'Some page content', (20 * unit, 200 * unit), font, unit, (fg,) * 3, unit)
    return img


@pytest.mark.parametrize('dark', [True, False])
@pytest.mark.parametrize('unit', [1, 2, 3])
@pytest.mark.parametrize('filled', [1, 2, 3, 4])
def test_counts_bars_in_dark_and_light_mode(filled, unit, dark):
    assert sd.detect_level(phone_screenshot(filled, dark=dark, unit=unit)) == filled


@pytest.mark.parametrize('filled,expected', [(1, 1), (3, 2), (4, 3), (5, 4)])
def test_five_bar_phones_are_scaled_to_four(filled, expected):
    assert sd.detect_level(phone_screenshot(filled, total=5)) == expected


@pytest.mark.parametrize('name,expected', [
    ('iphone_4g_3bars.png', 3),
    ('iphone_5g_2bars.png', 2),
])
def test_real_iphone_screenshots(name, expected):
    assert sd.detect_level(cv2.imread(str(FIXTURES / name))) == expected


def test_no_service_is_not_reported_as_full():
    assert sd.detect_level(phone_screenshot(0)) == 1


def test_images_without_signal_bars():
    blank = np.full((844, 390, 3), 255, np.uint8)
    assert sd.detect_level(blank) == 0
    text = blank.copy()
    cv2.putText(text, 'HELLO 12:30 LTE', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    assert sd.detect_level(text) == 0
    noise = np.random.default_rng(0).integers(0, 255, (844, 390, 3), np.uint8)
    assert sd.detect_level(noise) == 0


def test_undecodable_bytes():
    assert sd.decode_image(b'not an image') is None
