FROM python:3.12-slim
RUN pip install --no-cache-dir numpy pandas scipy requests yfinance openpyxl lxml html5lib beautifulsoup4 pypdf
WORKDIR /tmp
ENV HOME=/tmp
COPY forecast.py /usr/local/lib/python3.12/site-packages/forecast.py
