@echo off
cd /d "%~dp0"
py -m pip install -q pymupdf shapely numpy
py pdf_layer_scraper.py
pause
