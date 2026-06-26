from datasets import load_dataset, DatasetDict
from datasets import Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import evaluate

# Load the dataset
amharic_dataset = load_dataset("leyu-amharic/leyu-amharic-shewa-dialect")

# Split the 'train' key into 90% training and 10% testing
split_dataset = amharic_dataset["train"].train_test_split(test_size=0.1, seed=42)

# Reorganize into a standard DatasetDict
dataset = DatasetDict({
    "train": split_dataset["train"],
    "test": split_dataset["test"]
})

print(dataset)

# We use the pre-trained 'whisper-small' as our base brain
processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="amharic", task="transcribe")

# Instruct the dataset to automatically resample the audio column to 16kHz
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="amharic", task="transcribe")
model.config.suppress_tokens = []


def prepare_dataset(batch):
    # 1. Load and resample the audio data
    audio = batch["audio"]

    # 2. Extract the log-Mel spectrogram image representation
    batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]

    # 3. Tokenize the Amharic transcription text target into token IDs
    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch

# Apply this function to every row in our train and test datasets (this may take a few minutes)
dataset_mapped = dataset.map(prepare_dataset, remove_columns=dataset.column_names["train"], num_proc=1)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Separate audio spectrogram inputs and text label token IDs
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        # Pad the audio inputs to standard maximum shapes
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Pad the label text sequences to standard maximum lengths
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding token IDs with -100 so the model's loss calculation ignores them
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels

        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)


metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    # Replace -100 tokens that were used for padding
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    # Decode predictions and labels into strings
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    # Compute Word Error Rate
    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-amharic-shewa",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=1,  # Increase to 2 or 4 if you run out of GPU memory
    learning_rate=1e-5,
    warmup_steps=500,
    max_steps=4000,                 # Total training iterations
    gradient_checkpointing=True,
    fp16=True,                      # Use 16-bit precision for faster execution on GPU
    eval_strategy="steps",
    per_device_eval_batch_size=8,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=1000,
    eval_steps=1000,
    logging_steps=25,
    report_to=["none"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset_mapped["train"],
    eval_dataset=dataset_mapped["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

trainer.train()
