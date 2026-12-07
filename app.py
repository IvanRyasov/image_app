import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Быстрый рендеринг без GUI
import matplotlib.pyplot as plt

import tensorflow as tf
from flask import Flask, render_template, request
from flask_wtf import FlaskForm, RecaptchaField
from flask_wtf.file import FileField, FileRequired, FileAllowed
from wtforms import FloatField, SubmitField
from wtforms.validators import DataRequired, NumberRange
from werkzeug.utils import secure_filename

from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'my-super-secret-key-12345')

UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ТЕСТОВЫЕ КЛЮЧИ GOOGLE RECAPTCHA
app.config['RECAPTCHA_PUBLIC_KEY'] = os.environ.get('RECAPTCHA_PUBLIC_KEY', '6LeIxAcTAAAAAJcZVRqyHh71UMIEGNQ_MXjiZKhI')
app.config['RECAPTCHA_PRIVATE_KEY'] = os.environ.get('RECAPTCHA_PRIVATE_KEY', '6LeIxAcTAAAAAGG-vFI1TnRWxMZNFuojJ4WifJWe')

# Загружаем модель и "прогреваем" её одним пустым прогоном для исключения задержки на первом запросе
print("Инициализация нейросети...")
model = MobileNetV2(weights='imagenet')
dummy_input = tf.zeros((1, 224, 224, 3))
_ = model(dummy_input, training=False)
print("Нейросеть готова к быстрой работе!")

class ImageForm(FlaskForm):
    image = FileField('Выберите изображение (JPG, PNG)', validators=[
        FileRequired(message="Пожалуйста, выберите файл!"),
        FileAllowed(['jpg', 'jpeg', 'png'], 'Разрешены только картинки JPG и PNG!')
    ])
    scale = FloatField('Масштаб (например, 0.5 для уменьшения, 1.5 для увеличения)', default=1.0, validators=[
        DataRequired(message="Укажите масштаб!"),
        NumberRange(min=0.1, max=5.0, message='Масштаб должен быть от 0.1 до 5.0')
    ])
    recaptcha = RecaptchaField()
    submit = SubmitField('Обработать изображение')

def resize_image(img, scale):
    """Быстрое масштабирование через Pillow."""
    new_w = max(1, int(img.width * scale))
    new_h = max(1, int(img.height * scale))
    # BILINEAR работает в разы быстрее LANCZOS, качество визуально неотличимо
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)

def create_color_histogram_fast(img, save_path, title):
    """
    Ускоренное построение гистограммы:
    Сжимаем превью картинки перед подсчетом пикселей.
    """
    # Делаем быстрый thumbnail для расчета распределения (экономит секунды CPU)
    img_small = img.copy()
    img_small.thumbnail((400, 400), Image.Resampling.NEAREST)
    img_arr = np.array(img_small)
    
    fig, ax = plt.subplots(figsize=(4.5, 2.5), dpi=80) # Меньший DPI = мгновенная генерация
    ax.set_title(title, fontsize=9)
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.2)

    for i, color in enumerate(('red', 'green', 'blue')):
        hist, _ = np.histogram(img_arr[:, :, i], bins=128, range=(0, 256))
        ax.plot(np.linspace(0, 255, 128), hist, color=color, linewidth=1.2)

    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig) # Освобождаем память

def classify_image_fast(img):
    """Ускоренная классификация без вызова медленного predict()."""
    # Изменяем размер прямо в PIL (быстрее, чем через keras preprocessing)
    img_resized = img.resize((224, 224), Image.Resampling.BILINEAR)
    x = np.array(img_resized, dtype=np.float32)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    
    # Прямой вызов модели намного быстрее model.predict()
    preds = model(x, training=False).numpy()
    decoded = decode_predictions(preds, top=3)[0]
    return [f"{label.replace('_', ' ')} ({prob*100:.1f}%)" for (_, label, prob) in decoded]

@app.route('/', methods=['GET', 'POST'])
def index():
    form = ImageForm()
    result_data = None

    if form.validate_on_submit():
        f = form.image.data
        filename = secure_filename(f.filename)
        scale = form.scale.data

        orig_name = f"orig_{filename}"
        res_name = f"res_{filename}"
        hist_orig_name = f"hist_orig_{filename}.png"
        hist_res_name = f"hist_res_{filename}.png"

        orig_save_path = os.path.join(app.config['UPLOAD_FOLDER'], orig_name)
        res_save_path = os.path.join(app.config['UPLOAD_FOLDER'], res_name)
        hist_orig_path = os.path.join(app.config['UPLOAD_FOLDER'], hist_orig_name)
        hist_res_path = os.path.join(app.config['UPLOAD_FOLDER'], hist_res_name)

        # 1. Открываем изображение и ограничиваем гигантские разрешения (>2000px)
        orig_img = Image.open(f).convert('RGB')
        if max(orig_img.size) > 2000:
            orig_img.thumbnail((2000, 2000), Image.Resampling.BILINEAR)
        orig_img.save(orig_save_path, quality=85)

        # 2. Быстрое изменение размера
        resized_img = resize_image(orig_img, scale)
        resized_img.save(res_save_path, quality=85)

        # 3. Быстрое построение графиков
        create_color_histogram_fast(orig_img, hist_orig_path, "Цвета (Оригинал)")
        create_color_histogram_fast(resized_img, hist_res_path, "Цвета (Измененное)")

        # 4. Быстрая классификация
        predictions = classify_image_fast(orig_img)

        result_data = {
            'orig_filename': orig_name,
            'orig_size': f"{orig_img.width}x{orig_img.height}",
            'res_filename': res_name,
            'res_size': f"{resized_img.width}x{resized_img.height}",
            'hist_orig_filename': hist_orig_name,
            'hist_res_filename': hist_res_name,
            'predictions': predictions
        }

    return render_template('index.html', form=form, result=result_data)

if __name__ == '__main__':
    app.run(debug=True)