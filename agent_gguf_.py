# deepseek_chat_cuda.py
# Local ChatGPT-like interface with DeepSeek + CUDA streaming

from llama_cpp import Llama

MODEL_PATH = "deepseek-llm-7b-chat-Q6_K.gguf"

def init_model():
    """
    Load the GGUF model with CUDA acceleration.
    """
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=4096,       # context window size
        n_gpu_layers=-1,  # put all layers on GPU if VRAM allows
        verbose=False
    )
    return llm

def format_chat(history, user_input):
    """
    Formats conversation into a chat-style prompt.
    """
    messages = ""
    for role, text in history:
        if role == "user":
            messages += f"User: {text}\n"
        elif role == "assistant":
            messages += f"Assistant: {text}\n"
    messages += f"User: {user_input}\nAssistant:"
    return messages

def chat():
    llm = init_model()
    history = []

    print("💬 DeepSeek Chat (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Format conversation into prompt
        prompt = format_chat(history, user_input)

        print("Assistant: ", end="", flush=True)
        reply = ""
        for token in llm(prompt, stream=True, max_tokens=512, temperature=0.7, top_p=0.9, echo=False):
            piece = token["choices"][0].get("text", "")
            print(piece, end="", flush=True)
            reply += piece
        print()

        # Save to history
        history.append(("user", user_input))
        history.append(("assistant", reply.strip()))

if __name__ == "__main__":
    chat()
