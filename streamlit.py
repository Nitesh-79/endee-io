import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="AI RAG Assistant",
    layout="wide"
)

st.title("📚 AI Research Assistant")

# =========================
# FILE UPLOAD SECTION
# =========================

st.header("Upload PDF")

uploaded_file = st.file_uploader(
    "Upload a research paper",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Ingest Document"):

        files = {
            "file": (
                uploaded_file.name,
                uploaded_file,
                "application/pdf"
            )
        }

        try:
            response = requests.post(
                f"{API_URL}/upload",
                files=files
            )

            response.raise_for_status()

            st.success("Document uploaded & indexed!")
            st.json(response.json())

        except requests.exceptions.RequestException as e:
            st.error(f"Upload Failed: {e}")

        except ValueError:
            st.error("Server did not return valid JSON")
            st.text(response.text)


# =========================
# CHAT SECTION
# =========================

st.header("Ask Questions")

if "chat" not in st.session_state:
    st.session_state.chat = []

query = st.text_input(
    "Ask anything from your documents:"
)

if st.button("Ask"):

    if query.strip():

        try:
            response = requests.get(
                f"{API_URL}/ask",
                params={"query": query}
            )

            response.raise_for_status()

            data = response.json()

            answer = data.get(
                "answer",
                "No answer returned."
            )

            st.write(answer)

            st.session_state.chat.append(
                ("user", query)
            )

            st.session_state.chat.append(
                ("bot", answer)
            )

        except requests.exceptions.RequestException as e:
            st.error(f"Request Failed: {e}")

        except ValueError:
            st.error("Server did not return valid JSON")
            st.text(response.text)


# =========================
# CHAT HISTORY
# =========================

st.header("Conversation")

for role, msg in st.session_state.chat:

    if role == "user":
        st.markdown(
            f"🧑‍💻 **You:** {msg}"
        )

    else:
        st.markdown(
            f"🤖 **AI:** {msg}"
        )