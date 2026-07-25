# Voice Agent with STT Confidence Awareness

A real-time voice agent built with [LiveKit Agents](https://github.com/livekit/agents) framework that adjusts its behavior based on Deepgram speech recognition confidence scores. When confidence is high the agent responds normally; when confidence is low it asks the user to repeat.

## Architecture

```
User Microphone
      |
LiveKit Server (WebRTC transport)
      |
Deepgram STT (nova-3) --> transcript + confidence score
      |
on_user_turn_completed() hook -- intercepts confidence, injects system message
      |
LLM (Groq / Llama 3.3 70B via OpenAI-compatible API) -- receives text + confidence context
      |
ElevenLabs TTS (eleven_turbo_v2_5) -- synthesizes response
      |
User Speaker
```

**Components used:**

| Role | Provider | Model |
|------|----------|-------|
| STT | Deepgram | nova-3 |
| LLM | Groq (OpenAI-compatible) | llama-3.3-70b-versatile |
| TTS | ElevenLabs | eleven_turbo_v2_5 |

## How STT Confidence Is Passed to the LLM

Confidence flows through the LiveKit Agents pipeline in the following steps:

1. **Deepgram API** returns a JSON response containing `confidence` for each transcription alternative:
   ```json
   { "alternatives": [{ "transcript": "hello", "confidence": 0.95 }] }
   ```

2. **LiveKit Deepgram plugin** (`livekit-plugins-deepgram`) parses the response into a `SpeechData` object:
   ```python
   SpeechData(text="hello", confidence=0.95)
   ```

3. **AudioRecognition** module inside LiveKit Agents collects all final transcript segments and computes an average confidence:
   ```python
   confidence_avg = sum(final_confidences) / len(final_confidences)
   ```

4. The averaged value is stored in the `ChatMessage.transcript_confidence` field.

5. The **`on_user_turn_completed(turn_ctx, new_message)`** hook fires -- this is the key integration point. The agent reads `new_message.transcript_confidence` and, when confidence is below the high band, injects a system message into `turn_ctx` before the LLM generates a response:

   ```python
   async def on_user_turn_completed(self, turn_ctx, new_message):
       # No/zero confidence from STT -> treat as low and ask to clarify (safe default).
       confidence = new_message.transcript_confidence or 0.0

       if confidence < LOW_CONFIDENCE:      # < 0.6
           turn_ctx.add_message(
               role="system",
               content=f'[STT CONFIDENCE WARNING] "{text}" transcribed with LOW '
                       f"confidence ({confidence:.2f}). Ask the user to repeat.",
           )
       elif confidence < HIGH_CONFIDENCE:   # 0.6 – 0.8
           turn_ctx.add_message(
               role="system",
               content=f'[STT CONFIDENCE NOTICE] "{text}" has MEDIUM confidence '
                       f"({confidence:.2f}). Respond, but briefly confirm first.",
           )
       # High confidence (>= 0.8): respond normally, nothing added to the context.
   ```

6. The LLM sees this system message in the chat context and adjusts its response accordingly. On high-confidence turns nothing is injected, so the context stays clean and the agent simply answers.

## Prerequisites

- Python 3.10+
- API keys for the services listed below

## LiveKit Setup (Local)

This project uses **LiveKit Open Source** running locally.

Download the `livekit-server` binary for your platform from the official releases page:
https://github.com/livekit/livekit/releases

Place the binary into the `utils/` directory (or anywhere in your PATH).

When started with the `--dev` flag, LiveKit server automatically generates placeholder credentials and listens on `ws://localhost:7880`:

```
$ ./utils/livekit-server --dev

INFO  starting in development mode
INFO  no keys provided, using placeholder keys  {"API Key": "devkey", "API Secret": "secret"}
INFO  starting LiveKit server  {"portHttp": 7880, "nodeID": "ND_...", "version": "1.13.4"}
```

No additional configuration is needed -- the agent connects to the local server using these dev credentials:

```env
LIVEKIT_URL=ws://localhost:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
```

> **Alternative:** LiveKit Cloud (https://cloud.livekit.io) can be used instead. Replace the URL and credentials in `.env` with your cloud project values.

## Obtaining and Configuring API Keys

| Service | Sign Up URL | Environment Variable |
|---------|-------------|---------------------|
| Deepgram | https://console.deepgram.com | `DEEPGRAM_API_KEY` |
| Groq | https://console.groq.com/keys | `GROQ_API_KEY` |
| ElevenLabs | https://elevenlabs.io/app/settings/api-keys | `ELEVEN_API_KEY` |

All services provide free tiers sufficient for this project:

- **Deepgram** -- free credits upon registration, enough for extensive testing.
- **Groq** -- free API access with generous rate limits for Llama models.
- **ElevenLabs** -- free credits upon registration.

## Setup

### 1. Clone and create virtual environment

```bash
git clone <repo-url>
cd spsoft
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
# source venv/bin/activate     # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env` with your actual API keys:

```env
LIVEKIT_URL=ws://localhost:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
DEEPGRAM_API_KEY=your_deepgram_key
GROQ_API_KEY=gsk_your_groq_key
ELEVEN_API_KEY=your_elevenlabs_key
```

### 4. Start LiveKit server (local)

```bash
./utils/livekit-server --dev
```

### 5. Run the agent

In a separate terminal:

```bash
python agent.py dev
```

### 6. Connect a client

Open the LiveKit Agents Playground in your browser:
https://agents-playground.livekit.io/

Connect it to your LiveKit project to start a voice session with the agent.

**Console mode** (text input, no microphone needed):

```bash
python agent.py console
```

## Example Interactions

### High-confidence transcription (confidence > 0.8)

The user speaks clearly into the microphone:

```
User said: "I need help with my order"
STT confidence: 0.94
```

Agent log output:
```
INFO  confidence-agent  User said: 'I need help with my order' | STT confidence: 0.94
```

No system message is injected -- on high-confidence turns the context stays clean and
the agent responds directly.

Agent response:
```
"Of course! I'd be happy to help you with your order. Could you tell me your order
number or describe the issue you're experiencing?"
```

### Medium-confidence transcription (0.6 <= confidence < 0.8)

The user is understandable but the transcript is uncertain:

```
User said: "I need help with my order"
STT confidence: 0.72
```

Agent log output:
```
INFO  confidence-agent  Medium confidence (0.72) -- soft-confirming
```

System message injected into LLM context:
```
[STT CONFIDENCE NOTICE] The transcript "I need help with my order" has MEDIUM
confidence (0.72). Respond, but briefly confirm you understood correctly before
acting on it.
```

Agent response:
```
"Sure -- just to confirm, you'd like help with your order, correct? If so, tell me
the order number or what's going wrong."
```

### Low-confidence transcription (confidence < 0.6)

The user speaks quietly with background noise:

```
User said: "I need help with my order"
STT confidence: 0.35
```

Agent log output:
```
WARNING  confidence-agent  Low confidence (0.35) -- asking to clarify
```

System message injected into LLM context:
```
[STT CONFIDENCE WARNING] The user's speech was transcribed with LOW confidence (0.35).
The transcript may be inaccurate. Please ask the user to repeat or clarify.
```

Agent response:
```
"Sorry, I may have misunderstood you. Could you please repeat that?"
```

## Project Structure

```
spsoft/
├── agent.py            # Voice agent with confidence-aware logic
├── requirements.txt    # Python dependencies
├── .env.example        # Template for environment variables
├── .env                # Your actual API keys (git-ignored)
├── .gitignore
├── utils/              # Place livekit-server binary here (git-ignored)
└── README.md
```

## Key Implementation Details

### Confidence bands

Two thresholds split confidence into three bands (matching the spec's `> 0.8` /
`< 0.6` examples). They are defined in `agent.py` and overridable via environment
variables, so behavior can be tuned or demoed without a code change:

```python
HIGH_CONFIDENCE = float(os.getenv("STT_HIGH_CONFIDENCE", "0.8"))
LOW_CONFIDENCE  = float(os.getenv("STT_LOW_CONFIDENCE", "0.6"))
```

| Confidence | Behavior |
|-----------|----------|
| >= 0.8 (high) | Agent responds normally; nothing injected into the context |
| 0.6 – 0.8 (medium) | Agent responds but briefly confirms it understood correctly |
| < 0.6 (low) | Agent asks the user to repeat or clarify |

### The `on_user_turn_completed` hook

This is the core mechanism for confidence-aware behavior. It fires after Deepgram finishes transcribing a complete user utterance but **before** the LLM generates a response. This timing allows us to inject additional context (the confidence score) into the chat context that the LLM will use for generation.

### Groq as LLM provider

Groq provides an OpenAI-compatible API, so it is integrated via the `livekit-plugins-openai` plugin with a custom `base_url`:

```python
llm=openai.LLM(
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],  # fail fast if the key is missing
)
```

This approach works with any OpenAI-compatible provider (Together AI, Fireworks, etc.).

## Tips for Testing Low Confidence

Deepgram will produce lower confidence scores when you:

- Speak quietly or far from the microphone
- Have significant background noise
- Mumble or speak unclearly
- Speak in a language different from the one configured (`en`)
