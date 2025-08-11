import streamlit as st
import os
from dotenv import load_dotenv
from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.youtube import YouTubeTools

# --- Load environment variables ---
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="YouTube Video Summarizer", page_icon="🎥", layout="centered")

# --- CSS Styling ---
st.markdown("""
    <style>
    .title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        color: #ff0000;
    }
    .subtitle {
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 20px;
        
    }
    .stTextInput > div > input {
        border-radius: 10px;
        padding: 10px;
        border: 2px solid #ffcc00;
    }
    .stButton > button {
        background-color: #ff0000;
        color: #ffffff;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-size: 1rem;
        font-weight: bold;
        cursor: pointer;
        transition: 0.3s;
    }
    .stButton > button:hover {
        background-color: #008000; /* dark green */
        color: white;
    }        
    .summary-box {
        padding: 15px;
        border-radius: 8px;
        margin-top: 20px;
        font-size: 1rem;
        line-height: 1.6;
    }
            
    </style>
""", unsafe_allow_html=True)

# --- API Key Check ---
if not groq_api_key:
    st.error("❌ GROQ_API_KEY not found in `.env` file.")
    st.stop()

# --- Define Agent ---
yt_agent = Agent(
    name="YouTube Summarizer",
    role="Summarize YouTube videos",
    model=Groq(id="openai/gpt-oss-120b", api_key=groq_api_key),
    tools=[YouTubeTools()],
    instructions="Generate a concise summary of the video based on its transcript.",
    show_tool_calls=True,
    markdown=True,
)

# --- Initialize session state for history ---
if "history" not in st.session_state:
    st.session_state.history = []  # List of dicts: {"url": ..., "summary": ...}

# --- Sidebar: History Display ---
st.sidebar.title("📜 Summary History")
if st.session_state.history:
    for i, entry in enumerate(st.session_state.history):
        with st.sidebar.expander(f"Video {i+1}: {entry['url']}"):
            st.write(entry["summary"][:200] + "...")
            if st.button(f"❌ Delete", key=f"del_{i}"):
                st.session_state.history.pop(i)
                st.experimental_rerun()
    if st.button("🗑 Clear All History"):
        st.session_state.history.clear()
        st.experimental_rerun()
else:
    st.sidebar.info("No history yet.")

# --- Main UI ---
st.markdown("<div class='title'>🎥 YouTube Video Summarizer</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Paste a YouTube link below & get a concise AI-generated summary</div>", unsafe_allow_html=True)

video_url = st.text_input("YouTube Video URL", placeholder="Example: https://youtu.be/dQw4w9WgXcQ")

if st.button("🚀 Summarize Video"):
    if video_url.strip():
        with st.spinner("⏳ Fetching transcript & generating summary..."):
            try:
                result = yt_agent.run(video_url)

                if result and hasattr(result, "content") and result.content:
                    summary_text = result.content
                    st.markdown("### 📄 Video Summary")
                    st.markdown(f"<div class='summary-box'>{summary_text}</div>", unsafe_allow_html=True)
                    st.download_button("📥 Download Summary", summary_text, file_name="video_summary.txt")

                    # Save to history
                    st.session_state.history.append({"url": video_url, "summary": summary_text})
                else:
                    st.warning("⚠ No summary could be generated.")
            except Exception as e:
                st.error(f"❌ Error: {e}")
    else:
        st.warning("⚠ Please enter a valid YouTube video URL.")
