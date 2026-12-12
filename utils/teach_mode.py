"""Reusable Teach Mode component implementing the 8-part pedagogical framework."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import streamlit as st


@dataclass(frozen=True)
class PracticeQuestion:
    """Single practice question inside Teach Mode."""

    prompt: str
    options: Sequence[str]
    correct_index: int
    explanation: str


@dataclass(frozen=True)
class TeachConcept:
    """Complete 8-part Teach Mode payload for an undergraduate concept."""

    key: str
    title: str
    theoretical_explanation: str
    formula_latex: str
    variables_explanation: Sequence[tuple[str, str]]
    worked_example: str
    interactive_experiment: str
    common_mistakes: Sequence[str]
    practice_questions: Sequence[PracticeQuestion]


def render_teach_mode(concept: TeachConcept) -> None:
    """Render all 8 required pedagogical sections for a concept."""
    st.markdown(f"### Teach Mode: {concept.title}")

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.markdown("#### 1. Intuitive & Theoretical Explanation")
        st.write(concept.theoretical_explanation)

        st.markdown("#### 2. Mathematical Formula")
        st.latex(concept.formula_latex)

        st.markdown("#### 3. Meaning of Every Variable")
        for symbol, desc in concept.variables_explanation:
            st.markdown(f"- **{symbol}**: {desc}")

    with col_right:
        st.markdown("#### 4. Worked Numerical Example")
        st.info(concept.worked_example)

        st.markdown("#### 5. Guided Interactive Experiment")
        st.success(concept.interactive_experiment)

        st.markdown("#### 6. Common Student Mistakes")
        for mistake in concept.common_mistakes:
            st.warning(mistake)

    st.markdown("#### 7 & 8. Practice Check (Questions, Answers & Explanations)")
    for idx, q in enumerate(concept.practice_questions, start=1):
        with st.container(border=True):
            st.markdown(f"**Practice {idx}.** {q.prompt}")
            choice = st.radio(
                label=f"Select answer for Practice {idx}",
                options=list(q.options),
                index=None,
                key=f"teach_{concept.key}_q_{idx}",
                label_visibility="collapsed",
            )
            if st.button(
                "Check Answer",
                key=f"teach_{concept.key}_btn_{idx}",
                type="secondary",
            ):
                if choice is None:
                    st.info("Select an option above first, then click Check Answer.")
                else:
                    chosen_idx = list(q.options).index(choice)
                    if chosen_idx == q.correct_index:
                        st.success(f"Correct! {q.explanation}")
                    else:
                        correct_text = q.options[q.correct_index]
                        st.error(f"Not quite. Correct answer: **{correct_text}**")
                        st.caption(q.explanation)
