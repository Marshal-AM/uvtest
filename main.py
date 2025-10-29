import os
import librosa
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import pipeline

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found in .env file")

# Log in to Hugging Face
login(token=HF_TOKEN)

# Load Ultravox pipeline
print("Starting model loading...")
try:
    pipe = pipeline(
        model="fixie-ai/ultravox-v0_6-gemma-3-27b",
        trust_remote_code=True
    )
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Trying alternative model...")
    pipe = pipeline(
        model="fixie-ai/ultravox-v0_6-llama-3_1-8b",
        trust_remote_code=True
    )
    print("Alternative model loaded!")

# Load input audio
audio_path = "ipaudio.mp3"
print(f"Loading audio from: {audio_path}")
audio, sr = librosa.load(audio_path, sr=16000)
print(f"Audio loaded: {len(audio)} samples at {sr} Hz")
print(f"Audio duration: {len(audio)/sr:.2f} seconds")

# Define conversation turns
turns = [
    {
        "role": "system",
        "content": (
            "You are a friendly and helpful character. "
            "You love to answer questions for people in Colloquial Tamil. "
            "Use a mixture of Tamil and English words to speak in a casual tone!"
        ),
    },
    {
        "role": "user",
        "content": "<|audio|>",
    },
]

# Run the model
print("\nProcessing audio... Please wait.\n")

result = pipe(
    {"audio": audio, "turns": turns, "sampling_rate": sr},
    max_new_tokens=150,
)

print("\n--- Raw Output ---")
print(result)
print(f"Output type: {type(result)}")

# Try extracting text - handle different output formats
response = None

if isinstance(result, list) and len(result) > 0:
    if isinstance(result[0], dict):
        if "generated_text" in result[0]:
            response = result[0]["generated_text"]
        elif "content" in result[0]:
            response = result[0]["content"]
        elif "text" in result[0]:
            response = result[0]["text"]
        else:
            print(f"Available keys in result[0]: {list(result[0].keys())}")
elif isinstance(result, dict):
    if "generated_text" in result:
        response = result["generated_text"]
    elif "content" in result:
        response = result["content"]
    elif "text" in result:
        response = result["text"]
    else:
        print(f"Available keys in result: {list(result.keys())}")
elif isinstance(result, str):
    response = result

if response:
    print("\n--- Model Response ---")
    print(response)
    
    # Save to file
    with open("response.txt", "w", encoding="utf-8") as f:
        f.write(response)
    print(f"\nResponse saved to response.txt")
else:
    print("\nNo text response found in output.")
    print("This might indicate:")
    print("1. The audio is too noisy (model outputs '((noise))')")
    print("2. The audio doesn't contain clear speech")
    print("3. The model is still processing (try increasing max_new_tokens)")
    print("4. There's an issue with the model or input format")
