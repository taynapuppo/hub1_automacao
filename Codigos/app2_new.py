import gradio as gr
import os
from datetime import datetime
from model3 import Model

class Login:
    # Valid users and passwords (in a real system, use secure authentication!)
    valid_users = {
        "admin": "1234"
    }

    # Login function
    def login(self, username, password):
        if self.valid_users.get(username) == password:
            return gr.update(visible=False), gr.update(visible=True), (username, True), f"Welcome, {username}!"
        else:
            return gr.update(visible=True), gr.update(visible=False), (None, False), "Incorrect username or password."

    # Chatbot function
    def respond(self, message, state):
        username, authenticated = state
        if authenticated:
            return f"{username} said: {message}"
        else:
            return "You need to be logged in to use the chatbot."


class Interface:

    def __init__(self):
        self.model = Model()
        self.login = Login()

    def input_output(self, msg_user: str):
        try:
            output = self.model.query_with_context(msg_user)
            # Extracts the content of the response
            if hasattr(output, 'message') and hasattr(output.message, 'content'):
                return str(output.message.content)
            else:
                return str(output)
        except Exception as e:
            return f"Error processing query: {str(e)}"

    def add_historical(self, msg_user, historical):
        """
        Adds message to Gradio history.
        The actual history is now managed by ChatMemory in the model.
        """
        if not msg_user.strip():
            return '', historical
            
        assistant_msg = self.input_output(msg_user)
        historical.append([msg_user, assistant_msg])
        return '', historical

    def clear_conversation(self):
        """
        Clears both Gradio history and model memory.
        """
        self.model.clear_chat_history()
        return None

    def save_session(self):
        """
        Saves the current chat session.
        """
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"chat_session_{timestamp}.json"
            
            # Creates sessions directory if it doesn't exist
            os.makedirs("chat_sessions", exist_ok=True)
            filepath = os.path.join("chat_sessions", filename)
            
            success = self.model.save_chat_session(filepath)
            if success:
                return f"✅ Session successfully saved to: {filename}"
            else:
                return "❌ Error saving session"
        except Exception as e:
            return f"❌ Error saving session: {str(e)}"

    def load_session(self, file_path):
        """
        Loads a saved chat session.
        """
        try:
            if file_path is None:
                return "❌ No file selected", None
                
            success = self.model.load_chat_session(file_path.name)
            if success:
                # Reconstructs Gradio history from loaded memory
                chat_history = self.model.get_chat_history()
                gradio_history = []
                
                # Converts history to Gradio format
                lines = chat_history.split('\n')
                current_user = None
                current_assistant = None
                
                for line in lines:
                    if line.startswith('User: '):
                        current_user = line[6:]  # Remove 'User: '
                    elif line.startswith('Assistant: '):
                        current_assistant = line[11:]  # Remove 'Assistant: '
                        if current_user and current_assistant:
                            gradio_history.append([current_user, current_assistant])
                            current_user = None
                            current_assistant = None
                
                return "✅ Session loaded successfully!", gradio_history
            else:
                return "❌ Error loading session", None
        except Exception as e:
            return f"❌ Error loading session: {str(e)}", None

    def show_chat_context(self):
        """
        Shows the current conversation context (relevant tables, etc.)
        """
        try:
            context = self.model.chat_memory.get_relevant_context()
            if context:
                return f"📊 **Current Context:**\n\n{context}"
            else:
                return "📊 **Current Context:** No specific context identified yet."
        except Exception as e:
            return f"❌ Error getting context: {str(e)}"

    def get_session_info(self):
        """
        Returns information about the current session.
        """
        try:
            session_id = self.model.chat_memory.session_id
            msg_count = len(self.model.chat_memory.memory.chat_memory.messages)
            relevant_tables = len(self.model.chat_memory.relevant_tables)
            sql_queries = len(self.model.chat_memory.sql_context)
            
            info = f"""
**Session Information:**
- 🆔 Session ID: {session_id}
- 💬 Messages in Memory: {msg_count}
- 📋 Relevant Tables: {relevant_tables}
- 🔍 SQL Queries Executed: {sql_queries}
"""
            return info
        except Exception as e:
            return f"❌ Error getting information: {str(e)}"

    def launch(self, share=False):
        with gr.Blocks(theme=gr.themes.Monochrome()) as demo:
            login_state = gr.State((None, False))  # (username, authenticated)

            # Login screen
            with gr.Column(visible=True) as login_area:
                gr.Markdown("## Login")
                username_input = gr.Text(label="Username")
                password_input = gr.Text(label="Password", type="password")
                login_btn = gr.Button("Login")
                login_msg = gr.Textbox(label="", interactive=False)

            with gr.Column(visible=False) as chatbot_area:
                # Company logo
                gr.Image("logo_aguia.png", height=80, width=200, show_label=False, container=False)

                gr.Markdown('## SQL Assistant Chat - Águia Sistemas')
                gr.Markdown(
                    '''
                    **Intelligent SQL Assistant with Conversation Memory**
                    
                    This assistant can answer questions about Águia Sistemas data.
                
                    '''
                )
            
                with gr.Tabs():
                    # Main chat tab
                    with gr.Tab("💬 Chat"):
                        chatbot = gr.Chatbot(
                            label='Conversation with the Assistant',
                            height=500,
                            show_copy_button=True
                        )

                        with gr.Row():
                            msg = gr.Textbox(
                                label='Enter your question:',
                                placeholder='Ex: What was the revenue of establishment 2?',
                                scale=4
                            )
                            send_btn = gr.Button("Send", variant="primary", scale=1)

                        with gr.Row():
                            clear_btn = gr.Button("🗑️ Clear Conversation", variant="secondary")
                            context_btn = gr.Button("📊 View Context", variant="secondary")

                    # Session management tab
                    with gr.Tab("💾 Sessions"):
                        gr.Markdown("### Chat Session Management")

                        with gr.Row():
                            save_btn = gr.Button("💾 Save Current Session", variant="primary")
                            info_btn = gr.Button("ℹ️ Session Info", variant="secondary")

                        session_status = gr.Textbox(
                            label="Session Status",
                            interactive=False,
                            lines=3
                        )

                        gr.Markdown("### Load Saved Session")
                        file_input = gr.File(
                            label="Select session file (.json)",
                            file_types=[".json"]
                        )
                        load_btn = gr.Button("📁 Load Session", variant="primary")

                        load_status = gr.Textbox(
                            label="Load Status",
                            interactive=False
                        )

                    # Context and information tab
                    with gr.Tab("📋 Context"):
                        gr.Markdown("### Current Conversation Context")
                        context_display = gr.Markdown()
                        refresh_context_btn = gr.Button("🔄 Refresh Context")

            # Event handlers
            # def submit_message(msg_user, historical):
            #     return self.add_historical(msg_user, historical)

            def submit_message(msg_user, historical, login_state):
                username, authenticated = login_state
                if not authenticated:
                    return gr.update(value="You need to be logged in to use the chatbot."), historical
                return self.add_historical(msg_user, historical)

            def clear_and_update():
                self.clear_conversation()
                return None

            def save_and_show_status():
                return self.save_session()

            def load_and_show_status(file_path):
                status, history = self.load_session(file_path)
                return status, history

            def show_context():
                return self.show_chat_context()

            def show_session_info():
                return self.get_session_info()

            # Connect events
            # msg.submit(submit_message, inputs=[msg, chatbot], outputs=[msg, chatbot])
            # send_btn.click(submit_message, inputs=[msg, chatbot], outputs=[msg, chatbot])

            msg.submit(submit_message, inputs=[msg, chatbot, login_state], outputs=[msg, chatbot])
            send_btn.click(submit_message, inputs=[msg, chatbot, login_state], outputs=[msg, chatbot])

            clear_btn.click(clear_and_update, outputs=chatbot)
            
            save_btn.click(save_and_show_status, outputs=session_status)
            info_btn.click(show_session_info, outputs=session_status)
            
            load_btn.click(
                load_and_show_status, 
                inputs=file_input, 
                outputs=[load_status, chatbot]
            )
            
            context_btn.click(show_context, outputs=context_display)
            refresh_context_btn.click(show_context, outputs=context_display)


            # Connections
            login_btn.click(
                self.login.login,
                inputs=[username_input, password_input],
                outputs=[login_area, chatbot_area, login_state, login_msg]
            )

        demo.queue()
        demo.launch(share=share, server_name="192.168.1.97", server_port=7860)

if __name__ == "__main__":
    interface = Interface()
    interface.launch(share=True)