import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Для работы графиков на сервере без GUI
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, url_for
from flask_wtf import FlaskForm, RecaptchaField
from flask_wtf.file import FileField, FileRequired, FileAllowed
from wtforms import FloatField, SubmitField
from wtforms.validators import DataRequired, NumberRange
from werkzeug.utils import secure_filename

# Нейросеть MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image as keras_image

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'my-super-secret-key-12345')

# Папка для сохранения загрузок внутри static
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ТЕСТОВЫЕ КЛЮЧИ GOOGLE RECAPTCHA (всегда успешно проходят проверку)
app.config['RECAPTCHA_PUBLIC_KEY'] = os.environ.get('RECAPTCHA_PUBLIC_KEY', '6LeIxAcTAAAAAJcZVRqyHh71UMIEGNQ_MXjiZKhI')
app.config['RECAPTCHA_PRIVATE_KEY'] = os.environ.get('RECAPTCHA_PRIVATE_KEY', '6LeIxAcTAAAAAGG-vFI1TnRWxMZNFuojJ4WifJWe')

# Загружаем модель один раз
print("Загрузка нейросети MobileNetV2...")
model = MobileNetV2(weights='imagenet')
print("Нейросеть готова к работе!")

class ImageForm(FlaskForm):
    image = FileField('Выберите изображение (JPG, PNG)', validators=[
        FileRequired(message="Пожалуйста, выберите файл!"),
        FileAllowed(['jpg', 'jpeg', 'png'], 'Разрешены только картинки JPG и PNG!')
    ])
    scale = FloatField('Масштаб (например, 0.5 для уменьшения или 1.5 для увеличения)', default=1.0, validators=[
        DataRequired(message="Укажите масштаб!"),
        NumberRange(min=0.1, max=5.0, message='Масштаб должен быть от 0.1 до 5.0')
    ])
    recaptcha = RecaptchaField()
    submit = SubmitField('Обработать изображение')

def resize_image(input_path, output_path, scale):
    img = Image.open(input_path).convert('RGB')
    new_w = max(1, int(img.width * scale))
    new_h = max(1, int(img.height * scale))
    resized_img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized_img.save(output_path)
    return img, resized_img

def create_color_histogram(img, save_path, title):
    img_arr = np.array(img)
    colors = ('red', 'green', 'blue')
    plt.figure(figsize=(5, 3))
    plt.title(title, fontsize=10)
    plt.xlabel("Интенсивность цвета", fontsize=8)
    plt.ylabel("Кол-во пикселей", fontsize=8)
    
    for i, color in enumerate(colors):
        histogram, bin_edges = np.histogram(img_arr[:, :, i], bins=256, range=(0, 256))
        plt.plot(bin_edges[0:-1], histogram, color=color, linewidth=1)
        
    plt.xlim([0, 256])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def classify_image(image_path):
    img = keras_image.load_img(image_path, target_size=(224, 224))
    x = keras_image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x)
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

        # Имена файлов для сохранения
        orig_name = f"orig_{filename}"
        res_name = f"res_{filename}"
        hist_orig_name = f"hist_orig_{filename}.png"
        hist_res_name = f"hist_res_{filename}.png"

        # Абсолютные пути на диске
        orig_save_path = os.path.join(app.config['UPLOAD_FOLDER'], orig_name)
        res_save_path = os.path.join(app.config['UPLOAD_FOLDER'], res_name)
        hist_orig_path = os.path.join(app.config['UPLOAD_FOLDER'], hist_orig_name)
        hist_res_path = os.path.join(app.config['UPLOAD_FOLDER'], hist_res_name)

        # 1. Сохраняем оригинал
        f.save(orig_save_path)

        # 2. Масштабируем
        orig_img, res_img = resize_image(orig_save_path, res_save_path, scale)

        # 3. Строим графики
        create_color_histogram(orig_img, hist_orig_path, "Цвета (Оригинал)")
        create_color_histogram(res_img, hist_res_path, "Цвета (После масштабирования)")

        # 4. Классификация ИИ
        predictions = classify_image(orig_save_path)

        # Передаем в шаблон ТОЛЬКО имена файлов (пути сформирует url_for в HTML)
        result_data = {
            'orig_filename': orig_name,
            'orig_size': f"{orig_img.width}x{orig_img.height}",
            'res_filename': res_name,
            'res_size': f"{res_img.width}x{res_img.height}",
            'hist_orig_filename': hist_orig_name,
            'hist_res_filename': hist_res_name,
            'predictions': predictions
        }
    else:
        # Если форма отправлена с ошибками — выведем их в консоль для отладки
        if request.method == 'POST':
            print("Ошибки валидации формы:", form.errors)

    return render_template('index.html', form=form, result=result_data)

if __name__ == '__main__':
    app.run(debug=True)
