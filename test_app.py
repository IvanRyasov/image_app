import os
import pytest
from PIL import Image
from app import app, resize_image

@pytest.fixture
def client():
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False # Отключаем CSRF для тестов
    with app.test_client() as client:
        yield client

def test_home_page(client):
    """Тест загрузки главной страницы."""
    response = client.get('/')
    assert response.status_code == 200
    assert "Изменение масштаба".encode('utf-8') in response.data

def test_image_resizing(tmp_path):
    """Тест логики изменения размера картинки."""
    # Создаем тестовую картинку 100x100
    img_path = os.path.join(tmp_path, "test.png")
    img = Image.new('RGB', (100, 100), color='red')
    img.save(img_path)

    # Масштабируем в 2 раза
    orig, resized = resize_image(img_path, 2.0)
    assert orig.size == (100, 100)
    assert resized.size == (200, 200)

    # Масштабируем в 0.5 раза
    _, resized_half = resize_image(img_path, 0.5)
    assert resized_half.size == (50, 50)