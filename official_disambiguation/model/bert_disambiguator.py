import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertPreTrainedModel


class BertDisambiguator(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config

        self.bert = BertModel(config)

        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)

        self.scorer = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh(),
            nn.Dropout(classifier_dropout),
            nn.Linear(config.hidden_size, 1),
        )

        self.init_weights()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        candidate_mask=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        batch_size, num_candidates, seq_length = input_ids.size()

        input_ids = input_ids.view(batch_size * num_candidates, seq_length)
        attention_mask = attention_mask.view(batch_size * num_candidates, seq_length)
        token_type_ids = token_type_ids.view(batch_size * num_candidates, seq_length)

        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)

        scores = self.scorer(pooled_output)
        scores = scores.view(batch_size, num_candidates)

        if candidate_mask is not None:
            scores = scores.masked_fill(candidate_mask == 0, -1e9)

        probs = F.softmax(scores, dim=-1)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(scores, labels)

        return {
            "loss": loss,
            "scores": scores,
            "probs": probs,
            "pooled_output": pooled_output.view(batch_size, num_candidates, -1),
        }

    def encode(self, input_ids, attention_mask=None, token_type_ids=None):
        if input_ids.dim() == 2:
            input_ids = input_ids.unsqueeze(0)
            attention_mask = attention_mask.unsqueeze(0) if attention_mask is not None else None
            token_type_ids = token_type_ids.unsqueeze(0) if token_type_ids is not None else None
            squeeze = True
        else:
            squeeze = False

        batch_size, num_candidates, seq_length = input_ids.size()

        input_ids_flat = input_ids.view(batch_size * num_candidates, seq_length)
        attention_mask_flat = attention_mask.view(batch_size * num_candidates, seq_length) if attention_mask is not None else None
        token_type_ids_flat = token_type_ids.view(batch_size * num_candidates, seq_length) if token_type_ids is not None else None

        outputs = self.bert(
            input_ids_flat,
            attention_mask=attention_mask_flat,
            token_type_ids=token_type_ids_flat,
        )

        pooled_output = outputs[1]
        pooled_output = pooled_output.view(batch_size, num_candidates, -1)

        if squeeze:
            pooled_output = pooled_output.squeeze(0)

        return pooled_output
