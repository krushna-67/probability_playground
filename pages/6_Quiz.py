"""Module F: Interactive Quiz System (36 Randomized Questions)."""

from __future__ import annotations

import random

import pandas as pd
import streamlit as st

from utils.quiz_data import QUIZ_BANK, QuizQuestion
from utils.ui import apply_custom_theme, render_callout, render_page_header, render_sidebar_brand

st.set_page_config(
    page_title="Interactive Quiz | StatsLab",
    page_icon="📝",
    layout="wide",
)

apply_custom_theme()
render_sidebar_brand()

render_page_header(
    title="Interactive Quiz: Test Your Probability & Statistics Mastery",
    subtitle="Practice 36 curated multiple-choice questions across Easy, Intermediate, and Advanced levels with randomized ordering and full explanations.",
    badge="Assessment & Review",
)


def _start_new_quiz(topic_filter: str, diff_filter: str, num_questions: int) -> None:
    """Filter, randomize, and store a fresh quiz session in st.session_state."""
    pool = [
        q
        for q in QUIZ_BANK
        if (topic_filter == "All Topics" or q.topic == topic_filter)
        and (diff_filter == "All Difficulties" or q.difficulty == diff_filter)
    ]
    random.shuffle(pool)
    selected = pool[: min(num_questions, len(pool))]
    st.session_state["quiz_questions"] = selected
    st.session_state["quiz_submitted"] = False
    st.session_state["quiz_seed_counter"] = st.session_state.get("quiz_seed_counter", 0) + 1


all_topics = ["All Topics"] + sorted({q.topic for q in QUIZ_BANK})
all_diffs = ["All Difficulties", "Easy", "Intermediate", "Advanced"]

with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1.2, 1.0, 0.8, 0.9])
    with c1:
        topic_choice = st.selectbox("Topic Filter", options=all_topics)
    with c2:
        diff_choice = st.selectbox("Difficulty Level", options=all_diffs)
    matching_count = sum(
        1
        for q in QUIZ_BANK
        if (topic_choice == "All Topics" or q.topic == topic_choice)
        and (diff_choice == "All Difficulties" or q.difficulty == diff_choice)
    )
    with c3:
        max_q = max(1, matching_count)
        default_q = min(10, max_q)
        n_q = st.number_input("Questions", min_value=1, max_value=max_q, value=default_q, step=1)
    with c4:
        st.write("")
        st.write("")
        if st.button("Start / Randomize Quiz", type="primary", use_container_width=True):
            _start_new_quiz(topic_choice, diff_choice, int(n_q))

if "quiz_questions" not in st.session_state:
    _start_new_quiz(topic_choice, diff_choice, int(n_q))

questions: list[QuizQuestion] = st.session_state["quiz_questions"]
quiz_run_id = st.session_state.get("quiz_seed_counter", 1)

if not questions:
    st.warning("No questions match the selected filters.")
else:
    st.caption(f"Showing **{len(questions)}** randomized question(s) from a total bank of **{len(QUIZ_BANK)}** questions.")

    # Render questions inside a clean form or direct widgets
    for idx, q in enumerate(questions, start=1):
        with st.container(border=True):
            badge_color = {"Easy": "🟢", "Intermediate": "🟡", "Advanced": "🔴"}[q.difficulty]
            st.markdown(f"**Question {idx} of {len(questions)}** · `{q.topic}` · {badge_color} **{q.difficulty}**")
            st.markdown(q.prompt)
            st.radio(
                label=f"Select answer for Question {idx}",
                options=list(q.options),
                index=None,
                key=f"quiz_run_{quiz_run_id}_q_{q.id}",
                label_visibility="collapsed",
                disabled=st.session_state.get("quiz_submitted", False),
            )

    b_col1, b_col2 = st.columns([1.0, 1.0])
    with b_col1:
        if not st.session_state.get("quiz_submitted", False):
            if st.button("Submit Quiz & Grade Answers", type="primary", use_container_width=True):
                st.session_state["quiz_submitted"] = True
                st.rerun()
    with b_col2:
        if st.button("Retry with New Randomized Set", use_container_width=True):
            _start_new_quiz(topic_choice, diff_choice, int(n_q))
            st.rerun()

    # Results & Explanations
    if st.session_state.get("quiz_submitted", False):
        st.divider()
        st.markdown("## Quiz Results & Detailed Explanations")

        correct_count = 0
        answered_count = 0
        topic_stats: dict[str, list[int]] = {}

        for q in questions:
            chosen = st.session_state.get(f"quiz_run_{quiz_run_id}_q_{q.id}")
            is_correct = False
            if chosen is not None:
                answered_count += 1
                if list(q.options).index(chosen) == q.correct_index:
                    is_correct = True
                    correct_count += 1
            topic_stats.setdefault(q.topic, [0, 0])
            topic_stats[q.topic][1] += 1
            if is_correct:
                topic_stats[q.topic][0] += 1

        pct = (correct_count / len(questions)) * 100.0
        sm1, sm2, sm3 = st.columns(3)
        sm1.metric("Final Score", f"{correct_count} / {len(questions)}")
        sm2.metric("Percentage", f"{pct:.1f}%")
        sm3.metric("Answered", f"{answered_count} / {len(questions)}")

        if pct >= 85:
            render_callout("Excellent Mastery!", f"You scored {pct:.1f}%. Strong command of both concepts and computations.", "success")
        elif pct >= 60:
            render_callout("Solid Progress!", f"You scored {pct:.1f}%. Review the explanations below and revisit Teach Mode on missed topics.", "info")
        else:
            render_callout("Keep Practicing!", f"You scored {pct:.1f}%. Walk through the explanations below and experiment in the module simulators.", "warning")

        breakdown_df = pd.DataFrame(
            [
                {
                    "Topic": topic,
                    "Correct": vals[0],
                    "Total": vals[1],
                    "Accuracy": f"{(vals[0] / vals[1]) * 100:.0f}%",
                }
                for topic, vals in topic_stats.items()
            ]
        )
        st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

        st.markdown("### Question-by-Question Review")
        for idx, q in enumerate(questions, start=1):
            chosen = st.session_state.get(f"quiz_run_{quiz_run_id}_q_{q.id}")
            correct_text = q.options[q.correct_index]
            is_correct = chosen is not None and list(q.options).index(chosen) == q.correct_index
            with st.container(border=True):
                status = "✅ Correct" if is_correct else ("⚪ Unanswered" if chosen is None else "❌ Incorrect")
                st.markdown(f"**Q{idx} ({q.topic} · {q.difficulty}) — {status}**")
                st.markdown(q.prompt)
                st.write(f"- **Your answer:** {chosen if chosen is not None else 'No answer selected'}")
                st.write(f"- **Correct answer:** {correct_text}")
                st.info(f"**Explanation:** {q.explanation}")
