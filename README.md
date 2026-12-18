# PDF Layer Scraper

Drag a vector PDF map into the browser, preview its layers, and export them as GeoJSON.

## Features
- Lists and previews PDF layers
- Reads GeoPDF georeferencing and outputs lon/lat
- Adds legend land-use names and polygon labels to filled features
- Dashboard and command line in one Python script

## Run
    pip install -r requirements.txt
    python pdf_layer_scraper.py

Then open http://localhost:8000.

Command line:

    python pdf_layer_scraper.py map.pdf --list
    python pdf_layer_scraper.py map.pdf -o out --layers LAYER_NAME

## Limitations
- Raster (scanned) PDFs are not supported.
- Legend matching depends on the map layout, so check the attributes.
- PDFs without georeferencing need control points (`--gcp`, command line).

## Screenshot
![Dashboard](screenshot.png)
