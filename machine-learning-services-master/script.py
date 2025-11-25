import pdfplumber
import json

def pdf_to_json(pdf_path, json_path):
    with pdfplumber.open(pdf_path) as pdf:
        pages = []
        for page in pdf.pages:
            text = page.extract_text()
            pages.append(text)

    with open(json_path, 'w') as json_file:
        json.dump(pages, json_file, indent=4)