# Лабораторна робота №5: MLOps workflow з MLflow

Варіанти:
- CV: Dogs. Порівняння Global Average Pooling та Flatten, аналіз кількості параметрів.
- NLP: Fake News. Текст + довжина заголовка як додаткова ознака.

## 1. Встановлення

```bash
cd mlops_lab5
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2. Структура даних

### Dogs
Поклади зображення так:

```text
data/dogs/
  train/
    class_1/
    class_2/
  val/
    class_1/
    class_2/
```

Назви класів можуть бути будь-які, наприклад `beagle`, `husky`, `pug`.

### Fake News
Поклади файл:

```text
data/fake_news/train.csv
```

У CSV мають бути колонки:

```text
title,text,label
```

де `label`: 0 — real, 1 — fake.

## 3. Запуск

Окремо CV:

```bash
python src/cv_dogs.py --data_dir data/dogs
```

Окремо NLP:

```bash
python src/nlp_fake_news.py --data_dir data/fake_news
```

Усе разом:

```bash
python run_all.py
```

## 4. MLflow UI

```bash
mlflow ui
```

Після цього відкрий у браузері:

```text
http://127.0.0.1:5000
```

## 5. Що логуються

- гіперпараметри;
- loss, accuracy, F1 на кожній епосі;
- час навчання;
- CPU/RAM/GPU;
- норма градієнтів;
- confusion matrix;
- ROC-крива для NLP;
- графіки навчання;
- найкращі ваги `.pt`;
- фінальна модель у MLflow.

У коді зроблено 5 запусків для CV і 5 запусків для NLP, тобто разом 10 runs.
