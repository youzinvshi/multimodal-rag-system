from langchain_community.vectorstores import FAISS
from app.embeddings import get_clip_embeddings
from app.config import FAISS_INDEX_PATH
import os

if not os.path.exists(FAISS_INDEX_PATH):
    print("FAISS index not found")
    exit(1)

embeddings = get_clip_embeddings()
vectorstore = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Loaded {vectorstore.index.ntotal} vectors")

target_img = '3375134059.jpg'
found = False

for doc_id, doc in vectorstore.docstore._dict.items():
    if doc.metadata.get('image_name') == target_img:
        print(f"FOUND DOC for {target_img}")
        print(f"Content repr: {repr(doc.page_content)}")
        print(f"Metadata: {doc.metadata}")
        found = True
        break

if not found:
    print(f"Doc for {target_img} not found in docstore")
