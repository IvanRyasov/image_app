import os
import numpy as np
from PIL import Image
import matplotlib
# Используем бэкенд Agg для работы matplotlib на сервере без экрана
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flask import Flask, render_template, request
from flask_wtf import FlaskForm, RecaptchaField
from flask_wtf.file import FileField, FileRequired, FileAllowed
from wtforms import FloatField, SubmitField
from wtforms.validators import DataRequired, NumberRange
from werkzeug.utils import secure_filename

# Импорт нейросети MobileNetV2 для классификации
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image as keras_image

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'super-secret-dev-key')
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

# ТЕСТОВЫЕ КЛЮЧИ GOOGLE RECAPTCHA (работают локально и на сервере для тестов)
# Замените их на свои из Google Admin Console при необходимости
app.config['RECAPTCHA_PUBLIC_KEY'] = os.environ.get('RECAPTCHA_PUBLIC_KEY', '6LeIxAcTAAAAAJcZVRqyHh71UMIEGNQ_MXjiZKhI')
app.config['RECAPTCHA_PRIVATE_KEY'] = os.environ.get('RECAPTCHA_PRIVATE_KEY', '6LeIxAcTAAAAAGG-vFI1TnRWxMZNFuojJ4WifJWe')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Загрузка предобученной нейросети (загружается один раз при старте)
model = MobileNetV2(weights='imagenet')

# Форма с валидацией и Капчей
class ImageForm(FlaskForm):
    image = FileField('Выберите изображение (JPG, PNG)', validators=[
        FileRequired(),
        FileAllowed(['jpg', 'jpeg', 'png'], 'Только изображения!')
    ])
    scale = FloatField('Масштаб (например, 0.5 для уменьшения, 2.0 для увеличения)', validators=[
        DataRequired(),
        NumberRange(min=0.1, max=5.0, message='Масштаб должен быть от 0.1 до 5.0')
    ])
    recaptcha = RecaptchaField()
    submit = SubmitField('Обработать')

def resize_image(image_path, scale):
    """Изменяет размер изображения."""
    img = Image.open(image_path).convert('RGB')
    new_width = int(img.width * scale)
    new_height = int(img.height * scale)
    resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return img, resized_img

def create_color_histogram(img, save_path, title):
    """Создает график распределения цветов (RGB) изображения."""
    img_arr = np.array(img)
    colors = ('red', 'green', 'blue')
    
    plt.figure(figsize=(6, 4))
    plt.title(title)
    plt.xlabel("Интенсивность (0-255)")
    plt.ylabel("Количество пикселей")
    
    for i, color in enumerate(colors):
        histogram, bin_edges = np.histogram(img_arr[:, :, i], bins=256, range=(0, 256))
        plt.plot(bin_edges[0:-1], histogram, color=color)
        
    plt.xlim([0, 256])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close() # Обязательно закрываем график для очистки памяти

def classify_image(image_path):
    """Классифицирует изображение с помощью нейросети MobileNetV2."""
    img = keras_image.load_img(image_path, target_size=(224, 224))
    x = keras_image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    
    preds = model.predict(x)
    # Возвращаем топ-3 предсказания
    decoded = decode_predictions(preds, top=3)[0]
    results = [f"{label.replace('_', ' ')} ({prob*100:.1f}%)" for (_, label, prob) in decoded]
    return results

@app.route('/', methods=['GET', 'POST'])
def index():
    form = ImageForm()
    result_data = None

    if form.validate_on_submit():
        # 1. Сохранение исходного файла
        f = form.image.data
        filename = secure_filename(f.filename)
        orig_path = os.path.join(app.config['UPLOAD_FOLDER'], 'orig_' + filename)
        f.save(orig_path)

        scale = form.scale.data

        # 2. Изменение размера
        orig_img, resized_img = resize_image(orig_path, scale)
        resized_path = os.path.join(app.config['UPLOAD_FOLDER'], 'res_' + filename)
        resized_img.save(resized_path)

        # 3. Построение графиков цветов
        hist_orig_path = os.path.join(app.config['UPLOAD_FOLDER'], 'hist_orig_' + filename + '.png')
        hist_res_path = os.path.join(app.config['UPLOAD_FOLDER'], 'hist_res_' + filename + '.png')
        
        create_color_histogram(orig_img, hist_orig_path, "Распределение цветов (Оригинал)")
        create_color_histogram(resized_img, hist_res_path, "Распределение цветов (Измененное)")

        # 4. Классификация нейросетью
        predictions = classify_image(orig_path)

        result_data = {
            'orig_img': orig_path,
            'orig_size': f"{orig_img.width}x{orig_img.height}",
            'res_img': resized_path,
            'res_size': f"{resized_img.width}x{resized_img.height}",
            'hist_orig': hist_orig_path,
            'hist_res': hist_res_path,
            'predictions': predictions
        }

    return render_template('index.html', form=form, result=result_data)

if __name__ == '__main__':
    app.run(debug=True)