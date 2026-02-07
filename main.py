import os
from dotenv import load_dotenv
from huggingface_hub import login

# Load environment variables from .env file
load_dotenv()

# Access the variables
hf_token = os.getenv("hf_write_token")

# Login to Hugging Face
if hf_token:
    login(token=hf_token)
else:
    print("Warning: hf_write_token not found in environment variables")

from transformers import pipeline
from accelerate import Accelerator


def inference():
    # print("Hello from test-hf-transformer!")
    print(f"Database URL: {hf_token}")

    device = Accelerator().device

    _pipeline = pipeline("text-generation", model="meta-llama/Llama-2-7b-hf", device=device)
    print(_pipeline("The secret to baking a good cake is ", max_length=50)[0]['generated_text'])


from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset
from transformers import DataCollatorWithPadding
from transformers import TrainingArguments
from transformers import Trainer

def train():
    # print("Hello from test-hf-transformer!")
    _model = AutoModelForSequenceClassification.from_pretrained("distilbert/distilbert-base-uncased")
    _tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
    _dataset = load_dataset("rotten_tomatoes")

    def tokenize_dataset(dataset):
        return _tokenizer(dataset["text"])
    _dataset = _dataset.map(tokenize_dataset, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=_tokenizer)

    training_args = TrainingArguments(
        output_dir="distilbert-rotten-tomatoes",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        push_to_hub=True,
    )

    trainer = Trainer(
        model=_model,
        args=training_args,
        train_dataset=_dataset["train"],
        eval_dataset=_dataset["test"],
        processing_class=_tokenizer,
        data_collator=data_collator,
    )

    trainer.train()

    trainer.push_to_hub(commit_message="First trained model from the HF example", blocking=True)


def inference_trained():
    _pipeline = pipeline("text-classification", model="zxpatric/distilbert-rotten-tomatoes")
    # print(_pipeline("This movie was fantastic!"))
    print(_pipeline("This movie was ok. It was not great, but it was not terrible either."))


if __name__ == "__main__":
    # inference()
    # train()
    # inference_trained()
    _dataset = load_dataset("rotten_tomatoes")
    print(_dataset)

