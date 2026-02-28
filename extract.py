from pypdf import PdfReader
import os

folder = "data/transformers"

all_text = ""

for file in os.listdir(folder):
    if file.endswith(".pdf"):
        reader = PdfReader(os.path.join(folder, file))
        for page in reader.pages:
            text = page.extract_text()
            if text:
                all_text += text + "\n"
print("Total characters extracted:", len(all_text))
with open("raw_text.txt", "w", encoding="utf-8") as f:
    f.write(all_text)

print("Extraction done!")