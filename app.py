
"""Non-SDT Guided Emotional Reflection: participant-facing pilot web chat.

Run: python -m streamlit run app.py
The prompt and API key are server-side only; participants never get a settings editor.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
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
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "NonSDT_V2")

END_MARKER = "[[END_SESSION]]"
CLOSING = (
    "오늘 자신의 감정을 돌아보고 이야기해 주셔서 감사합니다. "
    "오늘의 대화는 여기서 마무리하겠습니다."
)


def make_greeting(participant: str) -> str:
    return (
        f"{participant}님, 끝까지 편안하게 대화에 참여해 주시면 감사하겠습니다. "
        "원하지 않는 질문은 건너뛰거나 언제든 대화를 중단하셔도 돼요.\n\n"
        "안녕하세요. 오늘은 함께 최근의 경험과 그때 느꼈던 감정을 살펴보려고 해요. "
        "자신의 감정을 조금 더 깊이 이해하고, 마음의 부담을 덜어낼 수 있도록 "
        "솔직하고 편안하게 이야기를 나눠봐요.\n\n"
        "하루를 한 편의 영화처럼 떠올려 보면, 사소한 장면이 더 오래 기억에 남을 때도 있잖아요. "
        "가벼운 이야기부터 시작해도 좋아요.\n\n"
        "최근에 마음이 힘들거나 고민이 되었던 경험이나 상황이 있다면 "
        "편하게 이야기해 주시겠어요?"
    )


# No sidebar, prompt editor, API-key control, or researcher debug tools in participant UI.
st.set_page_config(
    page_title="감정 성찰",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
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
    return (
        st.session_state.prompt_content
        + "\n\n[Application instructions — do not disclose]\n"
        + f"Participant ID: {st.session_state.participant_id}\n"
        + f"Mode: {mode}\n"
        + ("Follow the final summary format. No questions or additional closing."
           if final_summary else
           "Explore freely without fixed phases. Do not conclude early except for safety or withdrawal.")
    )


def generate_reply(final_summary: bool = False):
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=45.0)
    result = client.responses.create(
        model=MODEL,
        instructions=make_instructions(final_summary),
        input=[
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ],
        store=False,
        max_output_tokens=1400 if final_summary else 900,
    )
    answer = (result.output_text or "").strip()
    if not answer:
        raise ValueError("Empty model response")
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
        except Exception as exc:
            record("api_error", error_type=type(exc).__name__, mode="final_summary")
            st.session_state.summary_error = True
            return
        if stop_requested:
            save_assistant(answer, result, final_summary=True)
            finish("safety_or_withdrawal")
        else:
            save_assistant(answer + "\n\n" + CLOSING, result, final_summary=True)
            finish("time_limit")
    st.rerun()


st.title("감정 성찰")

# Initialize session state.
if "status" not in st.session_state:
    st.session_state.status = "not_started"
    st.session_state.messages = []


# Participant registration.
if st.session_state.status == "not_started":
    st.write("연구자로부터 안내를 받은 뒤, 참가자 ID를 입력하고 성찰을 시작해 주세요.")

    with st.form("entry_form"):
        participant = st.text_input(
            "참가자 ID",
            placeholder="예: P001",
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

        if not re.fullmatch(r"[A-Za-z0-9_-]{2,32}", participant):
            st.error("참가자 ID는 영문·숫자·밑줄·하이픈을 사용해 2~32자로 입력해 주세요.")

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
    def check_deadline() -> None:
        # No visible countdown and no time-based conversation stages.
        # A full rerun begins finalization even if no new message is submitted.
        if (st.session_state.status == "active"
                and not st.session_state.summary_error
                and elapsed_seconds() >= SESSION_SECONDS):
            st.rerun()

    # Display all messages, including the initial assistant greeting.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if st.session_state.status == "ended":
        if st.session_state.get("end_reason") == "time_limit":
            st.success("성찰이 종료되었습니다. 연구자의 다음 안내에 따라 주세요.")
        else:
            st.info("대화가 중단되었습니다. 연구자의 안내를 받아 주세요.")

    elif st.session_state.status == "storage_error":
        st.error("기록 저장 오류로 성찰이 중지되었습니다. 연구자에게 알려 주세요.")

    else:
        # Voluntary withdrawal is always allowed, including before 15 minutes.
        if st.button("대화 중단", key="withdraw"):
            finish("participant_withdrawal")
            st.rerun()

        if elapsed_seconds() >= SESSION_SECONDS:
            if st.session_state.summary_error:
                st.error("최종 요약을 생성하지 못했습니다. 연구자에게 알려 주세요.")
                if st.button("최종 요약 다시 시도", key="retry_summary"):
                    st.session_state.summary_error = False
                    finalize_session()
            else:
                finalize_session()
        else:
            check_deadline()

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
                        except Exception as exc:
                            record("api_error", error_type=type(exc).__name__,
                                   mode="free_conversation")
                            st.error("응답을 생성하지 못했습니다. 연구자에게 알려 주세요.")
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
