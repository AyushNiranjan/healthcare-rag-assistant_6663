
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class NLIVerifier:

    def __init__(
        self,
        model_name="cross-encoder/nli-deberta-v3-small"
    ):

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
        )

        self.model.eval()


    def verify(self, evidence, claim):

        inputs = self.tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.inference_mode():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

        scores = {}

        for i, probability in enumerate(probabilities):

            label = self.model.config.id2label[i]

            scores[label.lower()] = float(
                probability.item()
            )

        required_labels = {
            "entailment",
            "contradiction",
            "neutral"
        }

        if not required_labels.issubset(scores):

            raise ValueError(
                "Unexpected NLI model label configuration."
            )

        predicted_label = max(
            scores,
            key=scores.get
        )

        return {
            "label": predicted_label,
            "confidence": scores[predicted_label],
            "scores": scores
        }
