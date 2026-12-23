import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as ocr  # noqa: E402

FIXTURES = Path(__file__).parent / 'fixtures'


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(ocr, 'read_text', lambda image: 'TRUE-H 4G')
    return ocr.app.test_client()


def post(client, data):
    return client.post('/api/analyze', data={'image': (io.BytesIO(data), 'x.png')})


def test_health(client):
    assert client.get('/api/health').get_json() == {'status': 'ok'}


def test_analyze_returns_fields_the_web_app_reads(client):
    body = post(client, (FIXTURES / 'iphone_4g_3bars.png').read_bytes()).get_json()
    assert body['success'] is True
    assert body['signal_strength'] == 3
    assert body['network'] == '4G'


def test_analyze_rejects_bad_input(client):
    assert client.post('/api/analyze').status_code == 400
    for data in (b'', b'not an image'):
        assert post(client, data).get_json()['success'] is False


@pytest.mark.parametrize('text,expected', [
    ('10:46 5G 80', '5G'),
    ('10:46 LTE', 'LTE'),
    ('AIS 46', '4G'),
    ('TRUE 56 90%', '5G'),
    ('10:46', 'unknown'),
    ('09.56', 'unknown'),
    ('56%', 'unknown'),
    ('', 'unknown'),
])
def test_parse_network(text, expected):
    assert ocr.parse_network(text) == expected
