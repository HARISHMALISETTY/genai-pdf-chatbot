
import streamlit as st

from rag_pipeline import process_pdf, ask_question


# Page configuration
st.set_page_config(
    page_title="GenAI PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

# Application title
st.title("📚 AI-Powered PDF Chatbot")
st.caption("Upload a PDF and ask questions using Generative AI and RAG.")

# Initialize session state
if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Sidebar
with st.sidebar:

    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if st.button("Process PDF", use_container_width=True):

        if uploaded_file is not None:

            try:
                with st.spinner("Processing your PDF..."):

                    uploaded_file.seek(0)

                    index, chunks = process_pdf(uploaded_file)

                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.chat_history = []

                st.success("PDF processed successfully!")

            except Exception as e:
                st.error(f"Error processing PDF: {e}")

        else:
            st.warning("Please upload a PDF first.")


# Main chat interface
if st.session_state.index is not None:

    st.success("Your document is ready. Ask questions!")

    # Display previous conversation
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    question = st.chat_input("Ask something about your PDF...")

    if question:

        # Display user question
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:
                    answer, results = ask_question(
                        question,
                        st.session_state.index,
                        st.session_state.chunks
                    )

                    st.markdown(answer)

                    # Show retrieved document context
                    with st.expander("View retrieved document context"):

                        for i, result in enumerate(results, start=1):

                            st.markdown(f"**Chunk {i}**")
                            st.write(result["chunk"])
                            st.caption(
                                f"Distance: {result['distance']:.4f}"
                            )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error generating answer: {e}")

else:

    st.info("Upload a PDF from the sidebar and click Process PDF to begin.")
