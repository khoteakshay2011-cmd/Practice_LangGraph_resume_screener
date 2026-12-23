"""HR Candidate Screening app: Streamlit UI + LangGraph workflow.

Run locally with:  streamlit run main.py
"""

import os
from typing import Literal

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from typing_extensions import TypedDict


# ---------- 1. State and allowed AI answers ----------

class State(TypedDict, total=False):
    application: str
    experience_level: str
    skill_match: str
    response: str


# The AI can only answer with one of these exact values,
# so the routing below never breaks on a full sentence or a stray full stop.
class ExperienceResult(BaseModel):
    experience_level: Literal["Entry-level", "Mid-level", "Senior-level"]


class SkillResult(BaseModel):
    skill_match: Literal["Match", "No Match"]


# ---------- 2. Workflow ----------

@st.cache_resource(show_spinner=False)
def build_workflow(api_key: str):
    """Build the LangGraph workflow once and reuse it."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)

    def categorize_experience(state: State) -> State:
        prompt = ChatPromptTemplate.from_template(
            "Based on the following job application, categorize the candidate's "
            "experience as Entry-level, Mid-level or Senior-level.\n\n"
            "Application: {application}"
        )
        chain = prompt | llm.with_structured_output(ExperienceResult)
        result = chain.invoke({"application": state["application"]})
        return {"experience_level": result.experience_level}

    def assess_skillset(state: State) -> State:
        prompt = ChatPromptTemplate.from_template(
            "Based on this job application for a Python Developer, assess whether "
            "the candidate's skillset matches the role.\n\n"
            "Application: {application}"
        )
        chain = prompt | llm.with_structured_output(SkillResult)
        result = chain.invoke({"application": state["application"]})
        return {"skill_match": result.skill_match}

    def schedule_hr_interview(state: State) -> State:
        return {"response": "Candidate has been shortlisted for an HR interview."}

    def escalate_to_recruiter(state: State) -> State:
        return {
            "response": "Candidate has senior-level experience but doesn't match job skills."
        }

    def reject_application(state: State) -> State:
        return {"response": "Candidate doesn't meet JD and has been rejected."}

    def route_app(state: State) -> str:
        if state["skill_match"] == "Match":
            return "schedule_hr_interview"
        elif state["experience_level"] == "Senior-level":
            return "escalate_to_recruiter"
        else:
            return "reject_application"

    workflow = StateGraph(State)
    workflow.add_node("categorize_experience", categorize_experience)
    workflow.add_node("assess_skillset", assess_skillset)
    workflow.add_node("schedule_hr_interview", schedule_hr_interview)
    workflow.add_node("escalate_to_recruiter", escalate_to_recruiter)
    workflow.add_node("reject_application", reject_application)

    workflow.add_edge(START, "categorize_experience")
    workflow.add_edge("categorize_experience", "assess_skillset")
    workflow.add_conditional_edges(
        "assess_skillset",
        route_app,
        ["schedule_hr_interview", "escalate_to_recruiter", "reject_application"],
    )
    workflow.add_edge("schedule_hr_interview", END)
    workflow.add_edge("escalate_to_recruiter", END)
    workflow.add_edge("reject_application", END)

    return workflow.compile()


def get_api_key() -> str:
    """Read the key from Streamlit secrets, or from an environment variable."""
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.environ.get("OPENAI_API_KEY", "")


# ---------- 3. User interface ----------

st.set_page_config(page_title="HR Candidate Screening", page_icon="📋")

st.title("HR Candidate Screening")
st.write("Paste a job application to screen the candidate for the **Python Developer** role.")

api_key = get_api_key()
if not api_key:
    st.error("OpenAI API key not found. Add OPENAI_API_KEY to your Streamlit secrets.")
    st.stop()

with st.form("screening_form"):
    application = st.text_area(
        "Job application",
        height=220,
        placeholder="Example: I have 5 years of experience building APIs with Python and Django...",
    )
    submitted = st.form_submit_button("Screen candidate", type="primary")

if submitted:
    if not application.strip():
        st.warning("Please paste a job application first.")
        st.stop()

    try:
        with st.spinner("Screening the candidate..."):
            result = build_workflow(api_key).invoke({"application": application.strip()})
    except Exception as error:
        # Full details go to the app logs; the visitor sees only the error type.
        print(f"Screening failed: {error!r}")
        st.error(
            f"Screening failed ({type(error).__name__}). "
            "Check your OpenAI key and credit balance, then try again."
        )
        st.stop()

    st.subheader("Result")
    col1, col2 = st.columns(2)
    col1.metric("Experience level", result["experience_level"])
    col2.metric("Skill match", result["skill_match"])

    if result["skill_match"] == "Match":
        st.success(result["response"])
    elif result["experience_level"] == "Senior-level":
        st.warning(result["response"])
    else:
        st.error(result["response"])

    st.caption("This is an AI suggestion. A person should review it before any final decision.")
