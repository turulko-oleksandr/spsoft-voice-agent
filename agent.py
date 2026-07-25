import logging
import os

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import AgentSession, Agent
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.plugins import deepgram, openai, elevenlabs

load_dotenv()

logger = logging.getLogger("confidence-agent")

# Confidence bands (spec: high > 0.8 → respond normally, low < 0.6 → ask to repeat).
# Overridable via env so behavior is easy to tune/demo without a code change.
HIGH_CONFIDENCE = float(os.getenv("STT_HIGH_CONFIDENCE", "0.8"))
LOW_CONFIDENCE = float(os.getenv("STT_LOW_CONFIDENCE", "0.6"))


class ConfidenceAwareAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions=(
                "You are a helpful voice assistant. "
                "When the system indicates low STT confidence for user input, "
                "politely ask the user to repeat or clarify what they said. "
                "When confidence is high, respond normally to the user's request."
            ),
        )

    async def on_user_turn_completed(
        self,
        turn_ctx: ChatContext,
        new_message: ChatMessage,
    ) -> None:
        confidence = new_message.transcript_confidence or 0.0
        text = new_message.text_content or ""

        logger.info("User said: '%s' | STT confidence: %.2f", text, confidence)

        if confidence < LOW_CONFIDENCE:
            turn_ctx.add_message(
                role="system",
                content=(
                    f'[STT CONFIDENCE WARNING] The user\'s speech was transcribed as '
                    f'"{text}" with LOW confidence ({confidence:.2f}). The transcript '
                    f"may be inaccurate — ask the user to repeat or clarify."
                ),
            )
            logger.warning("Low confidence (%.2f) — asking to clarify", confidence)
        elif confidence < HIGH_CONFIDENCE:
            turn_ctx.add_message(
                role="system",
                content=(
                    f'[STT CONFIDENCE NOTICE] The transcript "{text}" has MEDIUM '
                    f"confidence ({confidence:.2f}). Respond, but briefly confirm you "
                    f"understood correctly before acting on it."
                ),
            )
            logger.info("Medium confidence (%.2f) — soft-confirming", confidence)


async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()

    session = AgentSession(
        stt=deepgram.STT(model="nova-3", language="en"),
        llm=openai.LLM(
            model="llama-3.3-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            # Fail fast with a clear KeyError naming the missing var instead of a
            # confusing auth error deep inside the SDK.
            api_key=os.environ["GROQ_API_KEY"],
        ),
        tts=elevenlabs.TTS(
            voice_id="JBFqnCBsd6RMkjVDRZzb",
            model="eleven_turbo_v2_5",
        ),
    )

    await session.start(
        room=ctx.room,
        agent=ConfidenceAwareAgent(),
    )


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
