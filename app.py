import gradio as gr
from agent import run_actor_critic_loop


def chat_fn(message: str, history) -> str:
    # Run the full Actor-Critic loop. only the final approved/status message is shown in the UI
    result = run_actor_critic_loop(
        user_message=message,
        history=history,
        scenario_id="interactive_gradio_chat",
    )
    return result["final_response"]


# Hebrew RTL Gradio chat UI
demo = gr.ChatInterface(
    fn=chat_fn,
    title="הצ׳אט האישי של אורי הרצוג",
    description="שאלו אותי שאלות על הלימודים, הניסיון התעסוקתי, הפרויקטים והמיומנויות שלי.",
    textbox=gr.Textbox(placeholder="הקלידו שאלה כאן...", rtl=True),
)

if __name__ == "__main__":
    demo.launch()