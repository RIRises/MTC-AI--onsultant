FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY solution.py app.py README.md .env.example /app/

# Создаем каталог для входных данных (questions.csv, knowledge-base.zip) и БД сессий
RUN mkdir -p /app/data

EXPOSE 8080

# По умолчанию запускается веб-интерфейс ИИ-консультанта.
# Для пакетной генерации submission.csv контейнер можно запустить командой: python solution.py
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
