"""
Interactive chat with HuggingFace fine-tuned models (like TinyLlama-Watson).

Usage:
    python chat_huggingface.py out-tinyllama-watson
"""

import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def chat(model_path):
    print(f"Loading model from {model_path}...")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Model loaded! ({model.num_parameters():,} parameters)")
    print("\n" + "="*70)
    print("Watson Chatbot (HuggingFace)")
    print("="*70)
    print("Type your questions as 'H: <question>'")
    print("Type 'quit' to exit")
    print("="*70 + "\n")

    conversation_history = ""

    while True:
        # Get user input
        user_input = input("You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        # Format input in Watson conversation style
        if not user_input.startswith("H:"):
            user_input = f"H: {user_input}"

        # Add to conversation history
        prompt = conversation_history + user_input + "\nWatson:"

        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.8,
                top_p=0.9,
                top_k=50,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )

        # Decode response
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract just Watson's response
        try:
            # Find Watson's response after the prompt
            watson_response = full_response[len(prompt):].split("\n")[0].split("H:")[0].strip()
        except:
            watson_response = full_response[len(prompt):].strip()

        print(f"\nModel: {user_input}")
        print(f"Watson: {watson_response}\n")

        # Update conversation history (keep last 2 exchanges to avoid context overflow)
        conversation_history = f"{user_input}\nWatson: {watson_response}\n\n"

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python chat_huggingface.py <model_path>")
        print("Example: python chat_huggingface.py out-tinyllama-watson")
        sys.exit(1)

    chat(sys.argv[1])
