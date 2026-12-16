
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

print("=" * 65)
print("DOCURESTORE GEMINI API CONNECTION TEST")
print("=" * 65)

# TEST 1: API KEY

print("\nTEST 1: API KEY CONFIGURATION")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("FAIL: API key not found.")
    raise SystemExit(1)

print("PASS: API key loaded securely")

# TEST 2: API CLIENT

print("\nTEST 2: GEMINI CLIENT")

client = genai.Client(api_key=api_key)

print("PASS: Gemini client created")

# TEST 3: AVAILABLE MODELS

print("\nTEST 3: AVAILABLE GENERATION MODELS")

available_models = []

try:
    for model in client.models.list():

        actions = model.supported_actions or []

        if "generateContent" in actions:
            name = model.name.replace("models/", "")
            available_models.append(name)
            print("-", name)

    print("\nTotal generation models:", len(available_models))
    print("PASS: Gemini API connection")

except Exception as error:
    print("FAIL:", type(error).__name__)
    print("Unable to retrieve available models.")
    raise SystemExit(1)

# TEST 4: SELECT MODEL

print("\nTEST 4: MODEL SELECTION")

preferred_models = [
    "gemini-3.5-flash-lite"
]

selected_model = next(
    (
        model for model in preferred_models
        if model in available_models
    ),
    None
)

if selected_model is None:
    print("No preferred model found.")
    print("Review the available model list first.")
    raise SystemExit(0)

print("Selected model:", selected_model)

# TEST 5: TEXT GENERATION

print("\nTEST 5: TEXT GENERATION")

try:
    response = client.models.generate_content(
        model=selected_model,
        contents=(
            "Reply with one short sentence confirming "
            "that the DocuRestore AI Assistant is connected."
        ),
        config=types.GenerateContentConfig(
            max_output_tokens=256
        )
    )

    if response.text:
        print("Gemini response:")
        print(response.text)
        print("\nPASS: Text generation")
    else:
        print("No text response received.")
        raise SystemExit(1)

except Exception as error:
    print("FAIL:", type(error).__name__)
    print("Error code:", getattr(error, "code", "Unknown"))
    print("Error status:", getattr(error, "status", "Unknown"))

    message = str(getattr(error, "message", error))
    message = message.replace(api_key, "[REDACTED]")

    print("Error message:", message)
    raise SystemExit(1)

print("\n" + "=" * 65)
print("ALL 5 GEMINI CONNECTION TESTS PASSED")
print("=" * 65)
print("Selected model:", selected_model)
print("DocuRestore is ready for AI integration.")
