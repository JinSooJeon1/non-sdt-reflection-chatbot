"""Non-SDT Guided Emotional Reflection: participant-facing pilot web chat.

Run: python -m streamlit run app.py
The prompt and API key are server-side only; participants never get a settings editor.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, OpenAI
from supabase import create_client

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
PROMPT_FILE = ROOT / "prompt.txt"


def get_server_prompt() -> str:
    """Read from secure deployment environment, or from local untracked prompt.txt."""
    from_env = os.getenv("SYSTEM_PROMPT", "").strip()
    if from_env:
        return from_env
    if PROMPT_FILE.exists():
        return PROMPT_FILE.read_text(encoding="utf-8").strip()
    return ""


LOG_DIR = ROOT / "logs"
MODEL = os.getenv("RESEARCH_MODEL", "gpt-6-luna")
SESSION_SECONDS = 15 * 60
API_TIMEOUT_SECONDS = 60.0
CHAT_MAX_OUTPUT_TOKENS = 3000
SUMMARY_MAX_OUTPUT_TOKENS = 4000
API_MAX_ATTEMPTS = 2  # Initial request plus one application-level retry.
CHAT_ERROR_MESSAGE = "응답을 생성하지 못했습니다. 한 번 더 말해주세요"
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "NonSDT_V4")

END_MARKER = "[[END_SESSION]]"
CLOSING = (
    "오늘 자신의 감정을 돌아보고 이야기해 주셔서 감사합니다. "
    "오늘의 대화는 여기서 마무리하겠습니다."
)


def chat_display_name(participant: str) -> str:
    """Use the last two Korean name characters in chat; keep existing IDs intact."""
    if re.fullmatch(r"[가-힣]+", participant):
        return participant[-2:]
    return participant


def make_greeting(participant: str) -> str:
    participant = chat_display_name(participant)
    return (
        f"{participant}님, 안녕하세요! 오늘은 함께 {participant}님의 경험과 그때 느꼈던 감정을 살펴보려고 해요. "
        "자신의 감정을 조금 더 깊이 이해하고, 함께 마음의 부담을 덜어낼 수 있도록 "
        "솔직하고 편안하게 이야기를 나눠봐요.\n\n"
        "최근에 마음이 힘들거나 고민이 되었던 경험이나 상황이 있다면 편하게 이야기해 주시겠어요?"
    )


# No sidebar, prompt editor, API-key control, or researcher debug tools in participant UI.
st.set_page_config(
    page_title="감정 성찰",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
)


# Mobile-only styling. Keep the timer out of the scrolling conversation while
# leaving the desktop layout and the session timing logic unchanged.
st.html("""
<style>
@media (max-width: 767px) {
    /* Leave room for Streamlit's own header above the fixed clock. */
    #reflection-session-clock {
        position: fixed;
        top: 3.75rem;
        left: 0;
        right: 0;
        z-index: 1000;
        display: flex;
        align-items: center;
        justify-content: center;
        box-sizing: border-box;
        height: 2.5rem;
        margin: 0;
        padding: 0.35rem 1rem;
        background: #f8fafc;
        color: #1f2937;
        border-bottom: 1px solid #dce2e9;
        font-size: 14px;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        line-height: 1.4;
    }
    /* Reserve space so the first content is not hidden behind the clock. */
    [data-testid="stMainBlockContainer"]:has(#reflection-session-clock) {
        padding-top: 7rem;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] blockquote {
        font-size: 14px;
        line-height: 1.5;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] :is(h1, h2, h3, h4, h5, h6) {
        font-size: 16px;
        line-height: 1.4;
    }
    /* Keep input at 16px to avoid automatic focus zoom in iOS Safari. */
    [data-testid="stChatInput"] textarea {
        font-size: 16px;
    }
}
</style>
""")


def render_clock(remaining: int) -> None:
    """Use the same timer markup for running and expired sessions."""
    remaining = max(0, remaining)
    st.markdown(
        f'<p id="reflection-session-clock"><strong>남은 시간: '
        f'{remaining // 60:02d}:{remaining % 60:02d}</strong></p>',
        unsafe_allow_html=True,
    )


def get_setting(name: str) -> str:
    """Read a server-side setting without exposing its value to participants."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, "")).strip()


@st.cache_resource
def get_supabase():
    """Create a server-side client; fail clearly if deployment settings are absent."""
    url = get_setting("SUPABASE_URL").rstrip("/")
    secret_key = get_setting("SUPABASE_SECRET_KEY")
    if not url:
        raise RuntimeError("SUPABASE_URL is missing from Streamlit Secrets")
    if not secret_key:
        raise RuntimeError("SUPABASE_SECRET_KEY is missing from Streamlit Secrets")
    if not url.startswith("https://") or "/rest/v1" in url:
        raise ValueError("SUPABASE_URL must be the project's https://...supabase.co base URL")
    return create_client(url, secret_key)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def record(event_type: str, **fields: object) -> None:
    """Save each event immediately with a UTC timestamp and local fallback copy.

    Supabase is required for a successful session; the local copy is temporary
    and can disappear after Streamlit Community Cloud restarts or redeploys.
    """
    record_data = {
        "timestamp_utc": utc_now(),
        "event": event_type,
        "session_id": st.session_state.session_id,
        "participant_id": st.session_state.participant_id,
        **fields,
    }

    # Attempt a local copy before the cloud write.
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_path = LOG_DIR / f"{st.session_state.session_id}.jsonl"
        with file_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record_data, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"LOCAL LOG BACKUP ERROR: {type(exc).__name__}", flush=True)

    try:
        get_supabase().table("reflection_events").insert({
            "timestamp_utc": record_data["timestamp_utc"],
            "session_id": record_data["session_id"],
            "participant_id": record_data["participant_id"],
            "event": record_data["event"],
            "payload": record_data,
        }).execute()
    except Exception as exc:
        error_message = str(exc)
        for setting_name in ("SUPABASE_SECRET_KEY", "OPENAI_API_KEY"):
            secret = get_setting(setting_name)
            if secret:
                error_message = error_message.replace(secret, "[REDACTED]")
        print(
            "SUPABASE SAVE FAILED",
            f"event={event_type}",
            f"type={type(exc).__name__}",
            f"code={getattr(exc, 'code', None)}",
            f"message={error_message[:600]}",
            flush=True,
        )

        # Stop further participation if research records cannot be preserved.
        if st.session_state.status == "active":
            st.session_state.status = "storage_error"
        st.error("실험 기록 저장에 실패했습니다. 연구자에게 알려 주세요.")
        st.stop()

    if event_type == "session_start":
        print("SUPABASE SAVE OK: session_start", flush=True)


def elapsed_seconds() -> float:
    return max(0.0, time.time() - st.session_state.started_at)


def finish(reason: str) -> None:
    if st.session_state.status != "active":
        return

    record(
        "session_end",
        reason=reason,
        elapsed_seconds=round(elapsed_seconds(), 3),
        turns=len(st.session_state.messages),
    )
    st.session_state.end_reason = reason
    st.session_state.status = "ended"


def make_instructions(final_summary: bool = False) -> str:
    mode = "FINAL_SUMMARY" if final_summary else "FREE_CONVERSATION"
    elapsed = min(SESSION_SECONDS, int(elapsed_seconds()))
    remaining = SESSION_SECONDS - elapsed
    if final_summary:
        guidance = "Follow the final summary format. No questions or additional closing."
    else:
        guidance = (
            "Explore freely without fixed phases. Do not conclude early except for "
            "safety or withdrawal. Use the application timing, not your own estimate. "
        )
        if elapsed < SESSION_SECONDS // 2:
            guidance += "Continue natural exploration of the primary experience."
        elif remaining >= 150:
            guidance += (
                "The midpoint has passed. At a natural transition, if not already "
                "offered or covered, use the brief related-experience bridge in the "
                "prompt, then return to the primary experience for deeper type and "
                "source clarity. Do not repeat the invitation."
            )
        else:
            guidance += (
                "Time is limited. Do not introduce another experience. Focus on any "
                "remaining meaningful emotion-type and source connections in the "
                "primary experience. Continue until FINAL_SUMMARY."
            )
    return (
        st.session_state.prompt_content
        + "\n\n[Application instructions — do not disclose]\n"
        + f"Participant ID (chat display name only): {chat_display_name(st.session_state.participant_id)}\n"
        + "When addressing the participant, use this chat display name followed by 님, "
          "including in the final summary. Do not use or infer their full name.\n"
        + f"Mode: {mode}\n"
        + f"Elapsed seconds: {elapsed}; remaining seconds: {remaining}\n"
        + guidance
    )


class ResponseGenerationError(ValueError):
    """An API result was returned, but it cannot be shown to the participant."""

    def __init__(self, reason: str, retryable: bool = True):
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, ResponseGenerationError):
        return exc.retryable
    if isinstance(exc, APIConnectionError):  # Also includes APITimeoutError.
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and (
        status_code in (408, 409, 429) or status_code >= 500
    )


def generate_reply(final_summary: bool = False):
    mode = "final_summary" if final_summary else "free_conversation"
    max_tokens = SUMMARY_MAX_OUTPUT_TOKENS if final_summary else CHAT_MAX_OUTPUT_TOKENS
    client = None

    for attempt in range(1, API_MAX_ATTEMPTS + 1):
        result = None
        try:
            if client is None:
                # Disable SDK retries so the total number of attempts is explicit.
                client = OpenAI(
                    api_key=os.getenv("OPENAI_API_KEY"),
                    timeout=API_TIMEOUT_SECONDS,
                    max_retries=0,
                )
            result = client.responses.create(
                model=MODEL,
                instructions=make_instructions(final_summary),
                input=[
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ],
                store=False,
                max_output_tokens=max_tokens,
            )
            status = getattr(result, "status", None)
            incomplete_reason = getattr(getattr(result, "incomplete_details", None), "reason", None)
            if status == "incomplete":
                raise ResponseGenerationError(
                    "incomplete_response", retryable=incomplete_reason != "content_filter"
                )
            if status not in (None, "completed"):
                raise ResponseGenerationError("non_completed_response", retryable=False)
            answer = (result.output_text or "").strip()
            if not answer.replace(END_MARKER, "").strip():
                raise ResponseGenerationError("empty_output")
        except Exception as exc:
            # Keep diagnostic metadata, not raw API error bodies or participant text.
            usage = getattr(result, "usage", None)
            output_details = getattr(usage, "output_tokens_details", None)
            response_error = getattr(result, "error", None)
            will_retry = (
                attempt < API_MAX_ATTEMPTS
                and is_retryable(exc)
                and (final_summary or elapsed_seconds() < SESSION_SECONDS)
            )
            record(
                "api_error",
                mode=mode,
                attempt=attempt,
                max_attempts=API_MAX_ATTEMPTS,
                will_retry=will_retry,
                elapsed_seconds=round(elapsed_seconds(), 3),
                error_type=type(exc).__name__,
                failure_reason=getattr(exc, "reason", None),
                status_code=getattr(exc, "status_code", None),
                error_code=getattr(exc, "code", None) or getattr(response_error, "code", None),
                request_id=getattr(exc, "request_id", None) or getattr(result, "_request_id", None),
                response_id=getattr(result, "id", None),
                response_status=getattr(result, "status", None),
                incomplete_reason=getattr(getattr(result, "incomplete_details", None), "reason", None),
                input_tokens=getattr(usage, "input_tokens", None),
                output_tokens=getattr(usage, "output_tokens", None),
                reasoning_tokens=getattr(output_details, "reasoning_tokens", None),
                max_output_tokens=max_tokens,
                timeout_seconds=API_TIMEOUT_SECONDS,
            )
            if not will_retry:
                raise
            # Never ask another ordinary conversation question past the deadline.
            if not final_summary and elapsed_seconds() >= SESSION_SECONDS:
                raise
        else:
            if attempt > 1:
                record(
                    "api_retry_success", mode=mode, attempt=attempt,
                    response_id=result.id, elapsed_seconds=round(elapsed_seconds(), 3),
                )
            return answer, result


def save_assistant(answer: str, result, final_summary: bool = False) -> None:
    usage = getattr(result, "usage", None)
    # Keep the existing numeric phase field for log compatibility only.
    # 1 = free conversation; 4 = final summary (no time-based exploration phases).
    record(
        "message",
        role="assistant",
        phase=4 if final_summary else 1,
        mode="final_summary" if final_summary else "free_conversation",
        elapsed_seconds=round(elapsed_seconds(), 3),
        text=answer,
        response_id=result.id,
        input_tokens=getattr(usage, "input_tokens", None),
        output_tokens=getattr(usage, "output_tokens", None),
    )
    st.session_state.messages.append({"role": "assistant", "content": answer})


def finalize_session() -> None:
    """Generate and save the final summary before ending a normal session."""
    if st.session_state.status != "active" or elapsed_seconds() < SESSION_SECONDS:
        return
    if not st.session_state.summary_started:
        record("phase_change", phase=4, phase_name="최종 요약",
               elapsed_seconds=round(elapsed_seconds(), 3))
        st.session_state.summary_started = True
    with st.spinner("함께 나눈 이야기를 정리하고 있어요..."):
        try:
            answer, result = generate_reply(final_summary=True)
            stop_requested = answer.splitlines()[-1].strip() == END_MARKER
            answer = answer.replace(END_MARKER, "").strip()
            if not answer:
                raise ValueError("Empty final summary")
        except Exception:
            st.session_state.summary_error = True
            st.rerun()  # Display the existing manual summary-retry control immediately.
            return
        if stop_requested:
            save_assistant(answer, result, final_summary=True)
            finish("safety_or_withdrawal")
        else:
            save_assistant(answer + "\n\n" + CLOSING, result, final_summary=True)
            finish("time_limit")
    st.rerun()


def scroll_to_final_summary() -> None:
    """Scroll to the summary after the final full-page rerun has rendered it."""
    script = """
    <script>
    (() => {
        const doc = document;
        const win = doc.defaultView;
        let tries = 0;
        function revealSummary() {
            const target = doc.getElementById("reflection-final-summary");
            if (!target || !target.getClientRects().length) {
                if (++tries < 30) win.setTimeout(revealSummary, 100);
                return;
            }
            target.scrollIntoView({behavior: "instant", block: "start"});
            // A second pass accounts for layout changes during the final rerun.
            win.setTimeout(() => {
                const current = doc.getElementById("reflection-final-summary");
                if (current) current.scrollIntoView({behavior: "instant", block: "start"});
            }, 250);
        }
        win.setTimeout(revealSummary, 150);
    })();
    </script>
    """
    try:
        # Current Streamlit versions can execute static JavaScript directly.
        st.html(script, unsafe_allow_javascript=True)
    except (AttributeError, TypeError):
        # Compatibility with older Streamlit versions used by existing deployments.
        from streamlit.components.v1 import html
        html(script.replace("const doc = document;", "const doc = window.parent.document;"),
             height=0, width=0)


st.title("감정 성찰")

# Initialize session state.
if "status" not in st.session_state:
    st.session_state.status = "not_started"
    st.session_state.messages = []


# Participant registration.
if st.session_state.status == "not_started":
    st.write("연구자로부터 안내를 받은 뒤, 본명을 한글로 입력하고 성찰을 시작해 주세요.")

    with st.form("entry_form"):
        participant = st.text_input(
            "참가자 이름",
            placeholder="예: 홍길동",
            max_chars=32,
        )
        consent_confirmed = st.checkbox(
            "연구 설명을 듣고 동의 절차를 완료했습니다."
        )
        submitted = st.form_submit_button(
            "성찰 시작",
            type="primary",
        )

    if submitted:
        participant = participant.strip()

        if not re.fullmatch(r"(?:[가-힣]{1,32}|[A-Za-z0-9_-]{2,32})", participant):
            st.error("본명을 한글로 입력해 주세요. (기존 참가자 ID도 사용할 수 있습니다.)")

        elif not consent_confirmed:
            st.error("연구 안내 및 동의 절차를 먼저 완료해 주세요.")

        elif not os.getenv("OPENAI_API_KEY"):
            st.error("챗봇 연결 설정이 완료되지 않았습니다. 연구자에게 알려 주세요.")

        elif not get_server_prompt():
            st.error("챗봇 설정이 완료되지 않았습니다. 연구자에게 알려 주세요.")

        else:
            prompt = get_server_prompt()

            st.session_state.session_id = str(uuid4())
            st.session_state.participant_id = participant
            st.session_state.started_at = time.time()
            st.session_state.prompt_content = prompt
            st.session_state.summary_started = False
            st.session_state.summary_error = False
            st.session_state.status = "active"
            greeting = make_greeting(participant)

            # Initialize the conversation with the assistant's greeting.
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": greeting,
                }
            ]

            # Save session start.
            record(
                "session_start",
                model=MODEL,
                prompt_version=PROMPT_VERSION,
                prompt_sha256=hashlib.sha256(
                    prompt.encode("utf-8")
                ).hexdigest(),
                planned_duration_seconds=SESSION_SECONDS,
            )

            # Save the initial assistant message to Supabase.
            record(
                "message",
                role="assistant",
                phase=1,
                mode="free_conversation",
                elapsed_seconds=round(elapsed_seconds(), 3),
                text=greeting,
            )

            st.rerun()


# Chat interface.
else:
    @st.fragment(run_every="1s")
    def show_clock() -> None:
        if st.session_state.status != "active":
            return
        elapsed = elapsed_seconds()
        remaining = max(0, math.ceil(SESSION_SECONDS - elapsed))
        render_clock(remaining)
        # A full rerun starts the final summary at 15 minutes.
        if elapsed >= SESSION_SECONDS and not st.session_state.summary_error:
            st.rerun()

    # Show the countdown above the conversation, as in the original UI.
    if st.session_state.status == "active":
        if elapsed_seconds() < SESSION_SECONDS:
            show_clock()
        else:
            render_clock(0)

    # Display all messages, including the initial assistant greeting.
    normal_completion = (
        st.session_state.status == "ended"
        and st.session_state.get("end_reason") == "time_limit"
    )
    for i, message in enumerate(st.session_state.messages):
        if normal_completion and i == len(st.session_state.messages) - 1:
            st.markdown(
                '<div id="reflection-final-summary" style="height:0; scroll-margin-top:4rem;"></div>',
                unsafe_allow_html=True,
            )
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if st.session_state.status == "ended":
        if normal_completion:
            st.success("성찰이 종료되었습니다. 우측 상단의 '다음으로 넘어가기' 를 눌러주세요.")
            if not st.session_state.get("final_summary_scroll_shown", False):
                scroll_to_final_summary()
                st.session_state.final_summary_scroll_shown = True
        else:
            st.info("대화가 중단되었습니다. 연구자의 안내를 받아 주세요.")

    elif st.session_state.status == "storage_error":
        st.error("기록 저장 오류로 성찰이 중지되었습니다. 연구자에게 알려 주세요.")

    else:
        if elapsed_seconds() >= SESSION_SECONDS:
            if st.session_state.summary_error:
                st.error("최종 요약을 생성하지 못했습니다. 연구자에게 알려 주세요.")
                if st.button("최종 요약 다시 시도", key="retry_summary"):
                    st.session_state.summary_error = False
                    finalize_session()
            else:
                finalize_session()
        else:
            user_text = st.chat_input("메시지를 입력하세요", max_chars=4000)

            if user_text:
                # Save the submitted message before requesting a reply.
                st.session_state.messages.append({"role": "user", "content": user_text})
                record(
                    "message", role="user", phase=1, mode="free_conversation",
                    elapsed_seconds=round(elapsed_seconds(), 3), text=user_text,
                )

                with st.chat_message("user"):
                    st.write(user_text)

                if elapsed_seconds() >= SESSION_SECONDS:
                    st.rerun()

                with st.chat_message("assistant"):
                    with st.spinner("답변 작성 중..."):
                        try:
                            answer, result = generate_reply()
                            stop_requested = answer.splitlines()[-1].strip() == END_MARKER
                            answer = answer.replace(END_MARKER, "").strip()
                            if not answer:
                                raise ValueError("Empty model response")
                        except Exception:
                            if elapsed_seconds() >= SESSION_SECONDS:
                                st.rerun()
                            st.error(CHAT_ERROR_MESSAGE)
                        else:
                            if stop_requested:
                                save_assistant(answer, result)
                                st.write(answer)
                                finish("safety_or_withdrawal")
                                st.rerun()
                            elif elapsed_seconds() >= SESSION_SECONDS:
                                # Do not ask another question after the deadline.
                                record("response_not_shown", response_id=result.id,
                                       reason="summary_due",
                                       elapsed_seconds=round(elapsed_seconds(), 3))
                                st.rerun()
                            else:
                                save_assistant(answer, result)
                                st.write(answer)

                if elapsed_seconds() >= SESSION_SECONDS:
                    st.rerun()
