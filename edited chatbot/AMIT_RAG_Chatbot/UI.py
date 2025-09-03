import gradio as gr
from app.api.main import rag_chatbot 

USER_MEMORY = {}

def chat_with_bot(user_message, chat_history=None, session_id="default"):
    if chat_history is None:
        chat_history = []

    bot_response = rag_chatbot(user_message) 


    chat_history.append((user_message, bot_response))

    return chat_history, chat_history 

with gr.Blocks() as demo:
    gr.Markdown("## 🤖 AMIT RAG Chatbot")

    chatbot = gr.Chatbot(label="Chat with AMIT RAG Bot")
    msg = gr.Textbox(placeholder="Type a message...", label="Your message")
    clear_btn = gr.Button("Clear Chat")

    msg.submit(chat_with_bot, [msg, chatbot], [chatbot, chatbot])
    clear_btn.click(lambda: [], chatbot, chatbot)

demo.launch()
