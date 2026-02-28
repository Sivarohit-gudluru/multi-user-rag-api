import re

with open("raw_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Remove messy spacing and extra line breaks
text = re.sub(r'\s+', ' ', text)

with open("clean_text.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("Cleaning done!")