from transformers import T5Tokenizer, T5Model
import torch
import json


import json
import torch

input_file =
with open(input_file, "r") as f:
    data = json.load(f)


one_hot = torch.tensor(data)

model_name = "t5-base"
model = T5Model.from_pretrained(model_name)
t5_embed_weights = model.get_input_embeddings().weight
#t5_embed_weights =  model.base_model.embed_tokens.weight

prompt_tokens_from_one_hot = (one_hot @ t5_embed_weights)#.unsqueeze(0)


closest_ids = []
for prompt_vector in prompt_tokens_from_one_hot:
    max_similarity = -1.0
    closest_id = -1
    for i, embed_vector in enumerate(t5_embed_weights):
        similarity = torch.cosine_similarity(prompt_vector, embed_vector, dim=0)
        if similarity > max_similarity and i != 3 and i!=32120 and i!=32116 and i!=32104 and i!=32115:
            max_similarity = similarity
            closest_id = i
    closest_ids.append(closest_id)

print("Closest IDs:", closest_ids)


