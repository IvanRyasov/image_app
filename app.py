import os
import sys
import uuid
import traceback
from datetime import datetime
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, session, redirect, url_for
from flask_wtf import FlaskForm, RecaptchaField
from flask_wtf.file import FileField, FileRequired, FileAllowed
from wtforms import FloatField, BooleanField, SubmitField
from wtforms.validators import DataRequired, NumberRange

from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'my-super-secret-key-12345')

UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['RECAPTCHA_PUBLIC_KEY'] = os.environ.get('RECAPTCHA_PUBLIC_KEY', '6LeIxAcTAAAAAJcZVRqyHh71UMIEGNQ_MXjiZKhI')
app.config['RECAPTCHA_PRIVATE_KEY'] = os.environ.get('RECAPTCHA_PRIVATE_KEY', '6LeIxAcTAAAAAGG-vFI1TnRWxMZNFuojJ4WifJWe')

# Ленивая загрузка нейросети
_model = None

def get_model():
    global _model
    if _model is None:
        print("--> Загрузка MobileNetV2...")
        _model = MobileNetV2(weights='imagenet')
        print("--> Нейросеть готова!")
    return _model


class ImageForm(FlaskForm):
    image = FileField('Выберите изображение (JPG, PNG)', validators=[
        FileRequired(message="Пожалуйста, выберите файл!"),
        FileAllowed(['jpg', 'jpeg', 'png'], 'Разрешены только картинки JPG и PNG!')
    ])
    scale = FloatField('Масштаб (от 0.1 до 5.0)', default=1.0, validators=[
        DataRequired(message="Укажите масштаб!"),
        NumberRange(min=0.1, max=5.0, message='Масштаб должен быть от 0.1 до 5.0')
    ])
    analyze = BooleanField('Выполнить анализ изображения нейросетью', default=False)
    recaptcha = RecaptchaField()
    submit = SubmitField('Обработать изображение')


def resize_image(img, scale):
    new_w = max(1, int(img.width * scale))
    new_h = max(1, int(img.height * scale))
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def create_color_histogram(img, save_path, title, max_y_limit=None):
    """Строит график. Если передан max_y_limit, шкала Y фиксируется для наглядного сравнения."""
    img_arr = np.array(img)
    total_pixels = img.width * img.height
    colors = ('red', 'green', 'blue')

    fig, ax = plt.subplots(figsize=(4.5, 2.5), dpi=80)
    ax.set_title(f"{title}\nВсего пикселей: {total_pixels:,}".replace(',', ' '), fontsize=8)
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.2)

    current_max_y = 0
    for i, color in enumerate(colors):
        hist, _ = np.histogram(img_arr[:, :, i], bins=128, range=(0, 256))
        ax.plot(np.linspace(0, 255, 128), hist, color=color, linewidth=1.2)
        current_max_y = max(current_max_y, hist.max())

    if max_y_limit:
        ax.set_ylim([0, max_y_limit * 1.05])
    else:
        ax.set_ylim([0, current_max_y * 1.05])

    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return current_max_y


def classify_image(img):
    model = get_model()
    img_resized = img.resize((224, 224), Image.Resampling.BILINEAR)
    img_array = np.array(img_resized, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array, verbose=0)
    decoded = decode_predictions(preds, top=3)[0]
    return [f"{label.replace('_', ' ')} ({prob*100:.1f}%)" for (_, label, prob) in decoded]


@app.route('/', methods=['GET', 'POST'])
def index():
    form = ImageForm()
    result_data = None
    error_message = None

    if 'history' not in session:
        session['history'] = []

    if form.validate_on_submit():
        try:
            f = form.image.data
            scale = form.scale.data

            orig_filename = (f.filename or '').lower()
            ext = '.png' if orig_filename.endswith('.png') else '.jpg'

            file_uid = uuid.uuid4().hex[:10]
            orig_name = f"orig_{file_uid}{ext}"
            res_name = f"res_{file_uid}{ext}"
            hist_orig_name = f"hist_orig_{file_uid}.png"
            hist_res_name = f"hist_res_{file_uid}.png"

            orig_save_path = os.path.join(app.config['UPLOAD_FOLDER'], orig_name)
            res_save_path = os.path.join(app.config['UPLOAD_FOLDER'], res_name)
            hist_orig_path = os.path.join(app.config['UPLOAD_FOLDER'], hist_orig_name)
            hist_res_path = os.path.join(app.config['UPLOAD_FOLDER'], hist_res_name)

            # 1. Сохранение оригинала
            with Image.open(f.stream) as raw_img:
                orig_img = raw_img.convert('RGB')

            if max(orig_img.size) > 1920:
                orig_img.thumbnail((1920, 1920), Image.Resampling.BILINEAR)

            orig_img.save(orig_save_path, quality=90)

            # 2. Масштабирование
            resized_img = resize_image(orig_img, scale)
            resized_img.save(res_save_path, quality=90)

            # 3. Графики (со связанным масштабом высоты)
            orig_max_y = create_color_histogram(orig_img, hist_orig_path, "Оригинал")
            create_color_histogram(resized_img, hist_res_path, "После масштабирования", max_y_limit=orig_max_y)

            # 4. Классификация
            predictions = None
            if form.analyze.data:
                predictions = classify_image(orig_img)

            # 5. Подсчет веса файлов
            orig_kb = round(os.path.getsize(orig_save_path) / 1024, 1)
            res_kb = round(os.path.getsize(res_save_path) / 1024, 1)
            
            # Разница в весе в процентах
            if orig_kb > 0:
                diff_pct = round(((res_kb - orig_kb) / orig_kb) * 100, 1)
                pct_str = f"{'+' if diff_pct > 0 else ''}{diff_pct}%"
            else:
                pct_str = "0%"

            result_data = {
                'orig_filename': orig_name,
                'orig_size': f"{orig_img.width}x{orig_img.height} ({orig_kb} КБ)",
                'res_filename': res_name,
                'res_size': f"{resized_img.width}x{resized_img.height} ({res_kb} КБ)",
                'hist_orig_filename': hist_orig_name,
                'hist_res_filename': hist_res_name,
                'predictions': predictions
            }

            # 6. Сохранение записи в историю сессии
            history_entry = {
                'time': datetime.now().strftime("%H:%M:%S"),
                'orig_res': f"{orig_img.width}x{orig_img.height}",
                'orig_kb': f"{orig_kb} КБ",
                'scale': f"{scale}x",
                'res_res': f"{resized_img.width}x{resized_img.height}",
                'res_kb': f"{res_kb} КБ",
                'pct_change': pct_str,
                'thumb': res_name,
                'ai_top': predictions[0] if predictions else "—"
            }

            history = session.get('history', [])
            history.insert(0, history_entry)
            session['history'] = history[:10]  # храним последние 10 операций
            session.modified = True

        except Exception as e:
            print("--- ОШИБКА ---", file=sys.stderr)
            traceback.print_exc()
            error_message = f"Произошла ошибка: {str(e)}"

    return render_template('index.html', form=form, result=result_data, error_message=error_message)


@app.route('/clear_history')
def clear_history():
    """Очистка сохраненной истории масштабирования."""
    session['history'] = []
    session.modified = True
    return redirect(url_for('index'))


if __name__ == '__main__':
    app.run(debug=True)