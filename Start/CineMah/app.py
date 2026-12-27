from html import escape
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel

load_dotenv()


class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract movie information from the paragraph. "
               "Do not guess: use null or an empty list for anything not stated.\n"
               "{format_instructions}"),
    ("human", "{paragraph}"),
])

EXAMPLE = (
    "The Lighthouse Keeper's Daughter, released in 2019, is a mystery drama "
    "directed by Mara Ellison. Starring Theo Vance and Ines Caldera, it follows "
    "a young woman who returns to her coastal hometown to learn why her father "
    "vanished. Audiences rated it 7.8."
)

st.set_page_config(page_title="Reel Notes", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500&family=Figtree:wght@400;500;600&display=swap');

[data-testid="stApp"], [data-testid="stHeader"] {
    background: #F6F4EF; color: #1D2230; color-scheme: light;
}
[data-testid="stToolbar"] { display: none; }
[data-testid="stApp"] :is(p, label, button, textarea, summary, dt, dd, li) {
    font-family: 'Figtree', system-ui, sans-serif;
}
[data-testid="stApp"] :is(p, label, summary) { color: #1D2230; }
.block-container { max-width: 44rem; padding-top: 3.5rem; }

.hero h1, .card h2 {
    font-family: 'Fraunces', Georgia, serif; font-weight: 500;
    letter-spacing: -0.02em; color: #1D2230; padding: 0; margin: 0;
}
.hero h1 { font-size: 2.6rem; }
.hero p { color: #646977 !important; margin: .4rem 0 1rem; }

[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextArea"] [data-baseweb="base-input"] {
    background: #FFFFFF; border-radius: .8rem;
}
[data-testid="stTextArea"] [data-baseweb="textarea"] { border: 1px solid #DDD8CD; }
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within { border-color: #8A3B2E; }
[data-testid="stTextArea"] textarea { color: #1D2230; line-height: 1.65; caret-color: #8A3B2E; }

[data-testid="stApp"] button {
    background: #FFFFFF; border: 1px solid #DDD8CD; border-radius: .6rem;
}
[data-testid="stApp"] button:hover { border-color: #8A3B2E; }
[data-testid="stApp"] button[data-testid="stBaseButton-primary"] {
    background: #8A3B2E; border-color: #8A3B2E;
}
[data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; font-weight: 600; }

.card {
    background: #FFFFFF; border: 1px solid #E5E0D5; border-top: 4px solid #8A3B2E;
    border-radius: 1rem; padding: 2rem; margin-top: 1rem;
    font-family: 'Figtree', system-ui, sans-serif; color: #1D2230;
}
.card .top { display: flex; justify-content: space-between; gap: 1rem; }
.card h2 { font-size: 2rem; line-height: 1.2; }
.card .score { font-family: 'Fraunces', Georgia, serif; font-size: 2rem;
               color: #8A3B2E; text-align: right; line-height: 1.2; }
.card small { display: block; font: 500 .8rem 'Figtree', sans-serif; color: #646977; }
.card .chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: 1rem 0; }
.card .chips span { background: #F3E9E6; color: #6F2F25; border-radius: 2rem;
                    padding: .2rem .75rem; font-size: .85rem; }
.card .summary { line-height: 1.7; margin: 0 0 1.5rem; }
.card dl { display: grid; grid-template-columns: 6rem 1fr; gap: .6rem;
           border-top: 1px solid #E5E0D5; padding-top: 1.25rem; margin: 0; }
.card dt { color: #646977; }
.card dd { margin: 0; font-weight: 500; }
[data-testid="stTextAreaRootElement"] { border: 1px solid #DDD8CD !important; border-radius: .8rem; }
[data-testid="stTextAreaRootElement"]:focus-within { border-color: #8A3B2E !important; }
[data-testid="stTextAreaRootElement"], [data-testid="stTextAreaRootElement"] * {
    background: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def extract(paragraph: str) -> Movie:
    final_prompt = prompt.invoke({
        "paragraph": paragraph,
        "format_instructions": parser.get_format_instructions(),
    })
    return parser.parse(get_model().invoke(final_prompt).content)


def set_text(text):
    st.session_state.paragraph = text
    st.session_state.pop("movie", None)


def render(movie: Movie):
    score = ""
    if movie.rating is not None:
        score = f'<div class="score">{movie.rating:g}<small>Rating</small></div>'
    chips = "".join(f"<span>{escape(g)}</span>" for g in movie.genre)
    year = movie.release_year or "Not mentioned"
    director = escape(movie.director or "Not mentioned")
    cast = escape(", ".join(movie.cast) or "Not mentioned")
    st.html(
        f'<div class="card"><div class="top"><h2>{escape(movie.title)}</h2>{score}</div>'
        f'<div class="chips">{chips}</div>'
        f'<p class="summary">{escape(movie.summary)}</p>'
        f"<dl><dt>Released</dt><dd>{year}</dd>"
        f"<dt>Director</dt><dd>{director}</dd>"
        f"<dt>Cast</dt><dd>{cast}</dd></dl></div>"
    )


st.html('<div class="hero"><h1>Reel Notes</h1>'
        "<p>Paste a paragraph about a film and get a tidy record of it.</p></div>")

paragraph = st.text_area(
    "Your paragraph", key="paragraph", height=180,
    placeholder="Paste a description, review or synopsis",
    on_change=lambda: st.session_state.pop("movie", None),
)

run_col, example_col, clear_col = st.columns(3)
run = run_col.button("Extract details", type="primary", use_container_width=True)
example_col.button("Try an example", on_click=set_text, args=(EXAMPLE,),
                   use_container_width=True)
clear_col.button("Clear", on_click=set_text, args=("",), use_container_width=True)

if run:
    st.session_state.pop("movie", None)
    if not paragraph.strip():
        st.warning("Add a paragraph first.")
    else:
        try:
            with st.spinner("Reading your paragraph"):
                st.session_state.movie = extract(paragraph)
        except Exception as error:
            st.error(f"Could not extract the details. Please try again.\n\n{error}")

if movie := st.session_state.get("movie"):
    render(movie)
    data = movie.model_dump_json(indent=2)
    with st.expander("View JSON"):
        st.code(data, language="json")
    st.download_button("Download JSON", data, "movie.json", "application/json")