import os
import PyPDF2

def load_docs(folder="docs"):
    documents = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        if file.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                documents.append(f.read())

        elif file.endswith(".pdf"):
            text = ""
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            documents.append(text)

    return documents


def chunk_text(text, chunk_size=500):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])

print("Ingest module loaded.")
print("Use load_docs() to read documents and chunk_text() to split text into chunks.")
print("Example:")
docs = load_docs()
for doc in docs:
    print("Document:")
    print(doc)
    print("Chunks:")
    for chunk in chunk_text(doc):
        print(chunk)