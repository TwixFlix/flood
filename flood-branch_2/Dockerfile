# 使用輕量級的 Python 3.10 映像檔
FROM python:3.10-slim

# 允許 Python 的 print 直接輸出到終端機 (適合雲端 Log)
ENV PYTHONUNBUFFERED True

# 複製本機程式碼到容器內
ENV APP_HOME /app
WORKDIR $APP_HOME
COPY . ./

# 安裝系統層級的依賴 (針對 matplotlib/rasterio 等套件有時需要)
RUN apt-get update && apt-get install -y libglib2.0-0 libsm6 libxext6 libxrender-dev && rm -rf /var/lib/apt/lists/*

# 安裝 Python 套件
RUN pip install --no-cache-dir -r requirements.txt

# 使用 gunicorn 啟動 Flask (Google Cloud Run 的標準作法)
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 0 app:app