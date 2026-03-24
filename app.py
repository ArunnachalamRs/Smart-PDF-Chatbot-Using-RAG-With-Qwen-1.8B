import streamlit as st
import tempfile
from utils import process_pdf

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# -------------------- MODEL --------------------
MODEL_NAME = "Qwen/Qwen1.5-0.5B-Chat"
device = "cpu"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    ).to(device)

    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# -------------------- UI --------------------
st.set_page_config(page_title="PDF Chatbot", layout="wide")

st.title("📄Smart PDF ChatBot Using RAG With Qwen")
st.markdown("Upload PDF → Ask → Get Answer")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

# -------------------- PROCESS PDF --------------------
if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    st.success("✅ PDF uploaded successfully!")

    if "vectorstore" not in st.session_state:
        with st.spinner("📚 Processing PDF..."):
            st.session_state.vectorstore = process_pdf(file_path)

    query = st.text_input("💬 Enter your question:")

    if st.button("🚀 Get Answer"):

        if not query:
            st.warning("⚠️ Enter a question")

        else:
            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": 3}
            )

            docs = retriever.get_relevant_documents(query)

            context = "\n".join([doc.page_content for doc in docs])

            # -------------------- PROMPT --------------------
            prompt = f"""
Answer ONLY using the context below.

Context:
{context}

Question:
{query}

Answer:
"""

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024
            ).to(device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=80,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # -------------------- CLEAN OUTPUT --------------------
            if "Answer:" in response:
                answer = response.split("Answer:")[-1].strip()
            else:
                answer = response.strip()

            answer = answer.split("\n")[0]

            st.subheader("📌 Answer:")
            st.success(answer)
