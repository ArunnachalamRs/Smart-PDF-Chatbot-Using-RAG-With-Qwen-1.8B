import streamlit as st
import tempfile
from utils import process_pdf

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# -------------------- MODEL --------------------
MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"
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
st.set_page_config(page_title="Smart PDF Chatbot", layout="wide")

st.title("📄 Smart PDF Chatbot Using RAG with QWEN 1.8B")
st.markdown("Upload PDF → Ask Question → Get Accurate Answer")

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
            st.warning("⚠️ Please enter a question")

        else:
            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": 5}
            )

            docs = retriever.get_relevant_documents(query)

            # -------------------- CONTEXT --------------------
            context = "\n".join([doc.page_content for doc in docs])

            # -------------------- SAFETY CHECK --------------------
            if len(context.strip()) == 0:
                st.error("❌ No relevant content found in PDF")
            else:

                # -------------------- STRICT PROMPT --------------------
                prompt = f"""
You must answer ONLY from the context below.

Rules:
- Do not use outside knowledge
- Do not generate new information
- If answer is not clearly in context, say: Not found in document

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
                    max_length=2048
                ).to(device)

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=80,
                        do_sample=False,
                        temperature=0.1,
                        pad_token_id=tokenizer.eos_token_id
                    )

                response = tokenizer.decode(outputs[0], skip_special_tokens=True)

                # -------------------- CLEAN OUTPUT --------------------
                if "Answer:" in response:
                    answer = response.split("Answer:")[-1].strip()
                else:
                    answer = response.strip()

                answer = answer.split("Context:")[0]
                answer = answer.split("Question:")[0]
                answer = answer.strip()
                answer = answer.split("\n")[0]

                # -------------------- FALLBACK (ANTI-HALLUCINATION) --------------------
                if len(answer) < 5 or "not found" in answer.lower():
                    answer = context[:300]   # fallback direct extract

                # -------------------- DISPLAY --------------------
                st.subheader("📌 Answer:")
                st.success(answer)