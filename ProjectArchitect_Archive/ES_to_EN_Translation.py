

import requests
from pdf2docx import Converter
from docx import Document
from docx2pdf import convert
import os

# 1. DeepL API setup
DEEPL_API_KEY = "3ca53b15-ef0a-4f68-b114-2a08e664da2a:fx"  # replace with your key
DEEPL_API_URL = "https://api-free.deepl.com/v2/translate"

# 2. Helper: Translate text with DeepL
def translate_text(text, target_lang="EN"):
    if not text.strip():
        return text  # skip empty text
    
    params = {
        "auth_key": DEEPL_API_KEY,
        "text": text,
        "target_lang": target_lang
    }
    response = requests.post(DEEPL_API_URL, data=params)
    result = response.json()
    return result["translations"][0]["text"]

# 3. Convert PDF → DOCX
def pdf_to_docx(pdf_file, docx_file):
    cv = Converter(pdf_file)
    cv.convert(docx_file)
    cv.close()

# 4. Translate DOCX content (preserving images and formatting)
def translate_docx(input_docx, output_docx):
    doc = Document(input_docx)
    
    # Translate paragraphs
    for para in doc.paragraphs:
        for run in para.runs:
            if run.text.strip():
                run.text = translate_text(run.text, "EN")
    
    # Translate table cells
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        if run.text.strip():
                            run.text = translate_text(run.text, "EN")
    
    doc.save(output_docx)

# 5. Convert DOCX → PDF
def docx_to_pdf(input_docx, output_pdf):
    convert(input_docx, output_pdf)

# 6. Main workflow
def translate_pdf(pdf_file, output_pdf):
    temp_docx = "temp.docx"
    translated_docx = "translated.docx"

    print("Converting PDF → DOCX...")
    pdf_to_docx(pdf_file, temp_docx)

    print("Translating DOCX (Spanish → English)...")
    translate_docx(temp_docx, translated_docx)

    print("Converting back DOCX → PDF...")
    docx_to_pdf(translated_docx, output_pdf)

    # cleanup
    os.remove(temp_docx)
    os.remove(translated_docx)
    print(f"✅ Translation complete: {output_pdf}")


# Example usage
translate_pdf(
    "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's/Sukarne/WinningProposal/Sukarne_proposal.pdf",
    "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's_ENG/Sukarne_Eng/Proposal/Sukarne_Response_Proposal_ENG_Converted.pdf"
)



