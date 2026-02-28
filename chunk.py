from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("clean_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = splitter.split_text(text)

with open("chunks.txt", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(chunk + "\n\n---\n\n")

print("Chunking done! Total chunks:", len(chunks))