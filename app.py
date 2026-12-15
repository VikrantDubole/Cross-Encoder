
import spaces
import gradio as gr


@spaces.GPU(duration=30)
def process_question(question):
    if not question or not question.strip():
        return "Please enter a question."

    return (
        f"Question received: {question}\n\n"
        "Retrieval and cross-encoder reranking "
        "will be connected in the next step."
    )


with gr.Blocks(title="Fine-Tuned Cross-Encoder RAG Demo") as demo:

    gr.Markdown(
        """
        # Fine-Tuned Cross-Encoder for RAG

        Ask a question to explore the retrieval and reranking pipeline.

        This application uses a fine-tuned cross-encoder trained
        on the HotpotQA dataset.
        """
    )

    question = gr.Textbox(
        label="Enter your question",
        placeholder="Ask something...",
        lines=2
    )

    submit = gr.Button("Submit Question", variant="primary")

    output = gr.Textbox(
        label="Application Response",
        lines=5
    )

    submit.click(
        fn=process_question,
        inputs=question,
        outputs=output
    )


if __name__ == "__main__":
    demo.launch()
