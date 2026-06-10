FROM python:3.11

WORKDIR /soil_fertile_prediction

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "model/prediction.py"]