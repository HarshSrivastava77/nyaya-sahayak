from collections.abc import Iterator
from typing import Literal

import streamlit as st

from nyaya.api.identity import trusted_visitor
from nyaya.config import get_settings
from nyaya.models import AskResponse, DomainModel
from nyaya.ui.client import ApiClient, ApiUnavailable

EXAMPLES = (
    "What is cheating under the Bharatiya Nyaya Sanhita?",
    "Which BNS section corresponds to IPC 420?",
    "Who is a consumer under the Consumer Protection Act?",
    "What does Section 107 of the Consumer Protection Act provide?",
    "What are the RBI rules for digital lending?",
)
STAGES = {
    "route": "Question classified",
    "rewrite": "Section references checked",
    "retrieve": "Sources retrieved",
    "grade": "Relevance checked",
    "generate": "Draft prepared",
    "ground": "Claims checked",
    "refuse": "Response prepared",
}


class Message(DomainModel):
    role: Literal["user", "assistant"]
    content: str
    response: AskResponse | None = None


def source_cards(response: AskResponse) -> None:
    st.caption(
        f"{response.latency_ms / 1000:.2f}s · INR {response.cost_inr:.4f}"
        + (" · Cached" if response.cached else "")
    )
    if response.mapping_notes:
        st.caption(" · ".join(response.mapping_notes))
    for source in response.sources:
        label = f"{source.act}, Section {source.section_no} · PDF page {source.page_start}"
        with st.expander(label):
            st.text(source.text)
            url = str(source.source_url).split("#", 1)[0] + f"#page={source.page_start}"
            st.link_button("Open official text", url, icon=":material/open_in_new:")


def main() -> None:
    st.set_page_config(page_title="NyayaSahayak", page_icon=":material/balance:", layout="centered")
    st.title("NyayaSahayak")
    st.caption("Explore two Indian Acts, with passages you can check.")
    st.session_state.setdefault("messages", [])
    selected = None
    with st.sidebar:
        st.header("Your law library")
        st.write("Bharatiya Nyaya Sanhita 2023 and Consumer Protection Act 2019")
        st.caption("Selected enacted texts. Amendments and other laws are outside this library.")
        mode = st.segmented_control(
            "Answer mode",
            ["agentic", "hybrid", "baseline"],
            default="agentic",
            key="mode",
        )
        if mode not in {"agentic", "hybrid", "baseline"}:
            st.error("Choose an answer mode.")
            st.stop()
        st.subheader("Try a question")
        for index, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example_{index}", width="stretch"):
                selected = example
        if st.button("Clear conversation", icon=":material/delete:"):
            st.session_state.messages = []
            st.rerun()
        st.caption("Not legal advice. Consult a qualified lawyer for your circumstances.")

    for value in st.session_state.messages:
        message = Message.model_validate(value)
        with st.chat_message(message.role):
            st.markdown(message.content)
            if message.response:
                source_cards(message.response)

    question = selected or st.chat_input(
        "Ask about these Acts or an IPC/BNS section",
        key="question",
        submit_mode="disable",
    )
    if not question:
        return
    message = Message(role="user", content=question)
    st.session_state.messages.append(message.model_dump(mode="json"))
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        status = st.status("Checking sources", expanded=False)
        result: AskResponse | None = None

        def tokens() -> Iterator[str]:
            nonlocal result
            settings = get_settings()
            visitor = trusted_visitor(dict(st.context.headers), settings)
            for event in ApiClient(settings, visitor).stream(question, mode):
                if event.progress:
                    status.update(label=STAGES.get(event.progress.node, "Checking sources"))
                if event.text:
                    yield event.text
                if event.response:
                    result = event.response

        try:
            st.write_stream(tokens())
            if result is None:
                raise ApiUnavailable("No complete response arrived")
            status.update(label="Response ready", state="complete")
            source_cards(result)
            st.session_state.messages.append(
                Message(
                    role="assistant",
                    content=result.answer,
                    response=result,
                ).model_dump(mode="json")
            )
        except (ApiUnavailable, ValueError) as error:
            status.update(label="Request stopped", state="error")
            st.error(str(error))
