import logging
import os

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import AgentSession, Agent
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.plugins import deepgram, openai, elevenlabs

load_dotenv()

logger = logging.getLogger("confidence-agent")
logger.setLevel(logging.INFO)

CONFIDENCE_THRESHOLD = 0.6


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

        logger.info(f"User said: '{text}' | STT confidence: {confidence:.2f}")

        if confidence < CONFIDENCE_THRESHOLD:
            turn_ctx.add_message(
                role="system",
                content=(
                    f"[STT CONFIDENCE WARNING] The user's speech was transcribed "
                    f"with LOW confidence ({confidence:.2f}). The transcript may be "
                    f"inaccurate. Please ask the user to repeat or clarify."
                ),
            )
            logger.warning(f"Low confidence ({confidence:.2f}) — asking to clarify")
        else:
            turn_ctx.add_message(
                role="system",
                content=(
                    f"[STT INFO] User input confidence: {confidence:.2f} (high). "
                    f"Respond normally."
                ),
            )


async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()

    session = AgentSession(
        stt=deepgram.STT(model="nova-3", language="en"),
        llm=openai.LLM(
            model="llama-3.3-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ.get("GROQ_API_KEY"),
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
