"""Small biomedical/synthetic-biology fine-tuning example."""

from neuro_coolc import NeuroTrainer


def main() -> None:
    trainer = NeuroTrainer(
        "Qwen/Qwen2.5-0.5B-Instruct",
        mode="4gb",
        protect_memory=True,
        max_length=256,
    )
    records = [
        {
            "instruction": "Explain a synthetic biology concept for a clinician.",
            "input": "What is a plasmid?",
            "output": "A plasmid is a small DNA molecule that can replicate separately from a chromosome.",
        },
        {
            "question": "Why are control groups useful in a medical study?",
            "answer": "They help distinguish an intervention's effect from other causes.",
        },
    ]
    trainer.train(records, steps=20, batch_size=1)
    trainer.save_pretrained("./neuro-coolc-medical-adapter")


if __name__ == "__main__":
    main()
