import pypdf
import re

reader = pypdf.PdfReader('AI2015_PGPI_social_networks.pdf')
text = ''.join(page.extract_text() for page in reader.pages)

# Try to find the algorithm section
with open('pdf_content.txt', 'w', encoding='utf-8') as f:
    f.write(text)
print("PDF content written to pdf_content.txt")
