"""Load the 4-bit base model, with or without a trained adapter, and run prompts through it."""


def start(path, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side='left')
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                      bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, attn_implementation='sdpa',
                                                 quantization_config=quantization, device_map={'': 0})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model.eval()


def render(tokenizer, chat):
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def yes_no(tokenizer):
    return [[tokenizer.encode(word, add_special_tokens=False)[0] for word in pair]
            for pair in (('Yes', 'yes'), ('No', 'no'))]


def ask(tokenizer, model, chats, tokens=1, batch=16, scores=False, begin=''):
    """Greedy replies, or the log-odds of Yes over No when scores=True. Order is preserved."""
    import torch
    prompts = [render(tokenizer, chat) + begin for chat in chats]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    yes, no = yes_no(tokenizer)
    for start_at in range(0, len(order), batch):
        ids = order[start_at:start_at + batch]
        inputs = tokenizer([prompts[i] for i in ids], return_tensors='pt', padding=True,
                           add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=1 if scores else tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
                                    output_logits=scores, return_dict_in_generate=True)
        if scores:
            logits = result.logits[0].float()
            values = (logits[:, yes].logsumexp(1) - logits[:, no].logsumexp(1)).tolist()
        else:
            new = result.sequences[:, inputs['input_ids'].shape[1]:]
            values = [begin + reply for reply in tokenizer.batch_decode(new, skip_special_tokens=True)]
        for i, value in zip(ids, values):
            out[i] = value
    return out
