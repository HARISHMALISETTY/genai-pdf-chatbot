
from pypdf import PdfReader


def extract_text_from_pdf(pdf_path):
    """
    Extract text from all pages of a PDF document.
    """

    reader = PdfReader(pdf_path)

    extracted_text = ""

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:
            extracted_text += page_text + "\n"

    if not extracted_text.strip():
        raise ValueError(
            "No readable text found. The PDF may be scanned."
        )

    return extracted_text


if __name__ == "__main__":

    pdf_path = input("Enter PDF file path: ")

    text = extract_text_from_pdf(pdf_path)

    print("\nPDF TEXT EXTRACTION SUCCESSFUL")
    print("--------------------------------")

    print(text[:2000])

    print("\nTotal characters:", len(text))
