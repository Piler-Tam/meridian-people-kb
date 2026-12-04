import os
from datetime import date

import httpx
import streamlit as st
from dotenv import load_dotenv

from kb.offline import CARRYOVER, FIRST_DAY, NO_POLICY, RELOCATION
from kb.rag import UNAVAILABLE, Answer, DatedAnswer

load_dotenv()
API_URL = os.getenv("KB_API_URL", "http://127.0.0.1:8000").rstrip("/")
DATE_UNVERIFIED = "The API could not confirm the selected policy date. Restart the knowledge base API and try again."


def render_answer(answer: Answer) -> None:
    if answer.status == "insufficient":
        st.info(answer.message)
        return
    numbers = {citation.id: index for index, citation in enumerate(answer.citations, start=1)}
    for claim in answer.claims:
        references = " ".join(f"[{numbers[source_id]}]" for source_id in claim.source_ids)
        st.text(f"{claim.text} {references}")
    for citation in answer.citations:
        label = f"[{numbers[citation.id]}] {citation.title} · {citation.section}"
        if citation.effective_from:
            label += f" · Effective {citation.effective_from.isoformat()}"
        with st.expander(label):
            st.text(citation.excerpt)


def main() -> None:
    st.set_page_config(page_title="Meridian People | HR Knowledge Base", page_icon="📘")
    st.title("Meridian People")
    st.caption("HR & Onboarding Knowledge Base")

    if "credentials" not in st.session_state:
        st.write("Sign in with a demo account to ask about company policies and onboarding.")
        with st.form("sign-in"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary")
        if submitted:
            try:
                response = httpx.get(f"{API_URL}/session", auth=(username.strip(), password), timeout=5)
                if response.status_code == 401:
                    st.error("Check your demo username and password.")
                    return
                response.raise_for_status()
            except httpx.HTTPError:
                st.error(UNAVAILABLE)
                return
            st.session_state.credentials = (username.strip(), password)
            st.session_state.role = response.json()["role"]
            st.session_state.offline = response.json()["offline"]
            st.rerun()
        return

    with st.sidebar:
        st.subheader("Demo account")
        st.write("HR" if st.session_state.role == "hr" else "Employee")
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()
        st.caption("This demo uses fictional company policies.")

    if st.session_state.offline:
        st.info("Offline walkthrough · Uses local search and scripted, extractive answers for the demo questions.")
        with st.expander("Demo questions"):
            for example in (RELOCATION, FIRST_DAY, CARRYOVER, NO_POLICY):
                st.text(example)

    with st.form("question"):
        question = st.text_input("Ask a question", placeholder="What should I complete before my first day?", max_chars=1000)
        as_of = st.date_input("Policies effective on", value=date.today(), format="YYYY-MM-DD")
        submitted = st.form_submit_button("Search policies", type="primary")
    if submitted:
        st.session_state.pop("result", None)
        st.session_state.pop("asked", None)
        if not question.strip():
            st.warning("Enter a question to search the knowledge base.")
            return
        try:
            with st.spinner("Searching policies…"):
                response = httpx.post(
                    f"{API_URL}/ask", auth=st.session_state.credentials,
                    json={"question": question, "as_of": as_of.isoformat()}, timeout=43,
                )
                if response.status_code == 401:
                    st.session_state.clear()
                    st.rerun()
                response.raise_for_status()
        except httpx.HTTPError:
            st.error(UNAVAILABLE)
            return
        try:
            answer = DatedAnswer.model_validate(response.json())
        except ValueError:
            st.error(DATE_UNVERIFIED)
            return
        if answer.as_of != as_of:
            st.error(DATE_UNVERIFIED)
            return
        st.session_state.asked = question.strip()
        st.session_state.result = answer

    result = st.session_state.get("result")
    if isinstance(result, DatedAnswer):
        st.subheader("Answer")
        st.caption(f"As of {result.as_of.isoformat()}")
        st.text(st.session_state.asked)
        render_answer(result)


if __name__ == "__main__":
    main()
