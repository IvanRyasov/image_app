import os
import io
import base64
import random
from flask import Flask, render_template, request, session, redirect, url_for, flash
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torchvision import models, transforms
import json
import pathlib

# Регистрация HEIC
from pillow_heif import register_heif_opener
register_heif_opener()

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_session'

# ✅ Максимальный размер изображения перед обработкой (экономия RAM)
MAX_IMAGE_SIZE = (1000, 1000)

# ✅ Загрузка классов ImageNet из локального файла
BASE_DIR = pathlib.Path(__file__).resolve().parent
LABELS_PATH = BASE_DIR / "data" / "imagenet-simple-labels.json"

try:
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        imagenet_classes = json.load(f)
except Exception:
    imagenet_classes = ["Неизвестный класс"] * 1000

# ✅ Ленивая загрузка модели (только при первом запросе к /process)
_model = None

def get_model():
    global _model
    if _model is None:
        try:
            m = models.mobilenet_v2(pretrained=True)
            m.eval()
            _model = m
        except Exception:
            return None
    return _model

def get_image_base64(img):
    img_io = io.BytesIO()
    img.save(img_io, 'JPEG', quality=85)
    img_io.seek(0)
    return base64.b64encode(img_io.getvalue()).decode('ascii')

def generate_histogram(img):
    plt.figure(figsize=(4, 3))
    colors = ('r', 'g', 'b')
    for i, col in enumerate(colors):
        hist = img.histogram()[i*256:(i+1)*256]
        plt.plot(hist, color=col)
    plt.title("Распределение цветов")
    plt.xlabel("Интенсивность")
    plt.ylabel("Пиксели")
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode('ascii')

def classify_image(img):
    try:
        m = get_model()
        if m is None:
            return "AI-модель временно недоступна"

        preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
        input_tensor = preprocess(img.convert('RGB'))
        input_batch = input_tensor.unsqueeze(0)

        with torch.no_grad():
            output = m(input_batch)

        _, index = torch.max(output, 1)
        return imagenet_classes[index[0].item()]
    except Exception:
        return "Классификация временно недоступна"

@app.route('/', methods=['GET'])
def index():
    num1, num2 = random.randint(1, 10), random.randint(1, 10)
    session['captcha_answer'] = str(num1 + num2)
    return render_template('index.html', num1=num1, num2=num2)

@app.route('/process', methods=['POST'])
def process():
    # Проверка капчи
    captcha_input = request.form.get('captcha')
    if captcha_input != session.get('captcha_answer'):
        flash("Неверная капча! Попробуйте снова.")
        return redirect(url_for('index'))

    if 'image' not in request.files:
        flash("Файл не загружен")
        return redirect(url_for('index'))

    file = request.files['image']
    if file.filename == '':
        return redirect(url_for('index'))

    # ✅ Получение масштаба с проверкой диапазона
    try:
        scale = float(request.form.get('scale', 1.0))
        scale = max(0.1, min(scale, 3.0))  # Ограничение: от 0.1 до 3.0
    except ValueError:
        flash("Некорректное значение масштаба")
        return redirect(url_for('index'))

    # ✅ Открытие изображения с защитой
    try:
        orig_img = Image.open(file.stream).convert('RGB')
    except Exception as e:
        flash(f"Ошибка при открытии файла: {str(e)}")
        return redirect(url_for('index'))

    # ✅ Уменьшение до максимального размера ПЕРЕД любой обработкой
    orig_img.thumbnail(MAX_IMAGE_SIZE, Image.LANCZOS)

    orig_size = orig_img.size

    # Генерация гистограммы оригинала
    try:
        orig_hist = generate_histogram(orig_img)
    except Exception:
        orig_hist = None

    # Кодирование оригинала в base64
    try:
        orig_b64 = get_image_base64(orig_img)
    except Exception:
        orig_b64 = None

    # Классификация нейросетью
    ai_class = classify_image(orig_img)

    # Изменение размера по масштабу
    new_size = (
        int(orig_img.width * scale),
        int(orig_img.height * scale)
    )
    try:
        resized_img = orig_img.resize(new_size, Image.LANCZOS)
    except Exception as e:
        flash(f"Ошибка масштабирования: {str(e)}")
        return redirect(url_for('index'))

    # Гистограмма и base64 для изменённого изображения
    try:
        resized_hist = generate_histogram(resized_img)
        resized_b64 = get_image_base64(resized_img)
    except Exception:
        resized_hist = None
        resized_b64 = None

    return render_template('result.html',
                           orig_img=orig_b64,
                           orig_hist=orig_hist,
                           res_img=resized_b64,
                           res_hist=resized_hist,
                           scale=scale,
                           ai_class=ai_class,
                           orig_size=orig_size,
                           new_size=new_size)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')