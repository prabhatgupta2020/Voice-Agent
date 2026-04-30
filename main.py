import gradio as gr
import ollama
import os
import time
from rag_engine import RAGEngine
from audio_handler import stt_model, text_to_speech_file

# --- 1. Initialize RAG ---
knowledge_base = [
    "It is a text and voice AI agent."
    # "Prabhat is a developer building a voice AI agent.",
    # "This agent uses Ollama, Whisper, and FAISS.",
    # "The project goal is to create a fully local and free AI system."
]
rag = RAGEngine(knowledge_base)

# --- 2. Main Logic Function ---
def process_voice_chat(audio_path, chat_history):
    if not audio_path or not os.path.exists(audio_path):
        return chat_history, None

    try:
        # Step: User Voice -> Whisper STT
        result = stt_model.transcribe(audio_path, fp16=False)
        user_text = result["text"]
        
        if not user_text.strip() or len(user_text) < 2:
            return chat_history, None

        # Step: RAG Intelligence
        context = rag.retrieve(user_text)

        # --- FIX: ROBUST HISTORY CLEANING ---
        ollama_messages = [{"role": "system", "content": f"Answer short using context: {context}"}]
        
        for msg in chat_history:
            # Handle both dictionary-style and tuple-style history
            if isinstance(msg, dict):
                role = msg.get("role", "user")
                content_data = msg.get("content", "")
            else:
                # Fallback for old tuple style [[user, assistant]]
                role = "user"
                content_data = msg[0]

            # Extract plain text from Gradio 6.x list format if necessary
            if isinstance(content_data, list):
                text_content = "".join([item.get("text", "") for item in content_data if isinstance(item, dict)])
            else:
                text_content = str(content_data)
                
            if text_content.strip():
                ollama_messages.append({"role": role, "content": text_content})
        
        ollama_messages.append({"role": "user", "content": user_text})

        # Step: LLM Response (Ollama Streaming)
        stream = ollama.chat(model='llama3', messages=ollama_messages, stream=True)
        
        # Initialize the new messages in history
        chat_history.append({"role": "user", "content": user_text})
        chat_history.append({"role": "assistant", "content": ""})
        
        full_response = ""
        for chunk in stream:
            content = chunk['message']['content']
            full_response += content
            chat_history[-1]["content"] = full_response
            yield chat_history, None 

        # Step: Audio Output
        audio_file = text_to_speech_file(full_response)
        full_audio_path = os.path.abspath(audio_file)
        
        yield chat_history, full_audio_path
        
    except Exception as e:
        print(f"Terminal Error: {e}")
        yield chat_history, None

# --- 3. UI Construction ---
with gr.Blocks(title="Voice Agent") as demo:
    gr.Markdown("# 🎙️ AI Assistant")
    
    # REMOVED type="messages" to fix the TypeError
    chatbot = gr.Chatbot(label="Conversation", height=450)
    
    with gr.Row():
        audio_input = gr.Audio(
            sources="microphone", 
            type="filepath", 
            label="Microphone", 
            elem_id="user_mic"
        )
        audio_output = gr.Audio(
            visible=True, 
            autoplay=True, 
            elem_id="ai_speech",
            label="AI Voice Response"
        )

    audio_input.stop_recording(
        fn=process_voice_chat,
        inputs=[audio_input, chatbot],
        outputs=[chatbot, audio_output]
    )

    audio_output.change(
        None, None, None, 
        js="""
        () => {
            console.log("AI finished. Restarting loop...");
            setTimeout(() => {
                const clearBtn = document.querySelector('#user_mic button[aria-label="Clear"]');
                if (clearBtn) clearBtn.click();

                setTimeout(() => {
                    const recordBtn = document.querySelector('#user_mic button[aria-label="Record from microphone"]');
                    if (recordBtn) {
                        recordBtn.click();
                        // Auto-Stop after 7 seconds
                        setTimeout(() => {
                            const stopBtn = document.querySelector('#user_mic button[aria-label="Stop recording"]');
                            if (stopBtn) stopBtn.click();
                        }, 7000);
                    }
                }, 1000);
            }, 1500);
        }
        """
    )

if __name__ == "__main__":
    demo.queue().launch(
        theme=gr.themes.Soft(),
        allowed_paths=[os.getcwd()]
    )