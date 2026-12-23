# IC OCR service

A small Flask service that reads the text off a photo of an integrated circuit. Part of my graduation project: the Laravel API in [Gadget Guru API](https://github.com/MGhait/gadget-guru-api) sends the photo here, this service reads the markings on the chip, and the API matches the part code it gets back against the IC catalog.

## How it fits with the API

1. The app uploads a photo of the chip
2. This service reads every piece of text it can find on the chip and returns each one with a confidence score and its position in the image
3. The API pulls the part code out of that text with a regex and searches the catalog with it

The service does one thing: image in, text out. It has no database and does not know anything about ICs.

## What it exposes

`POST /ocr`, sent as multipart form data with one field, `image`.

A successful read returns every detected text block:

```json
{
  "results": [
    {
      "text": "LM358",
      "confidence": 0.93,
      "position": [[10, 20], [80, 20], [80, 40], [10, 40]]
    }
  ]
}
```

Errors:

- `400` with `{"error": "No image provided"}` when the `image` field is missing
- `400` with `{"error": "Empty filename"}` when the field is there but the filename is empty
- `500` with `{"error": "OCR failed: ..."}` when the read itself fails

## Stack

- Python 3.10, Flask 3.1
- EasyOCR 1.7.2 on PyTorch, CPU only (`gpu=False`)
- OpenCV (headless build) to decode the uploaded bytes
- gunicorn for serving, one worker and one thread with a 120 second timeout (`Procfile`)

## Running it locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

The app listens on `PORT` if it is set, otherwise on 5000. To try it:

```bash
curl -F "image=chip.jpg" http://localhost:5000/ocr
```

The first run downloads the EasyOCR model weights, so it needs network access once. After that it works offline.

## Notes

- The OCR reader is created once when the module loads, so the model is loaded at startup instead of on every request.
- The image is decoded and processed in memory; nothing is written to disk.
- Only English is enabled (`['en']`), which is what chip markings need.
- The image is converted to grayscale before the read, which helps with the low-contrast print on some chips.
