from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
import torch
import time

model_path = "/home/zhao/projects/qwen-deploy/models/Qwen3.5-4B-AWQ-4bit"

print("Loading processor...")
processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True
)

print("Loading model...")
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    low_cpu_mem_usage=False,
)
model = model.to("cuda")
model.eval()

messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "请用三句话介绍什么是大语言模型。"}
        ],
    }
]

text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = processor(
    text=[text],
    return_tensors="pt"
)
inputs = {k: v.to(model.device) for k, v in inputs.items()}

print("Generating...")
start = time.time()
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
    )
end = time.time()

generated_ids = output[0][inputs["input_ids"].shape[1]:]
response = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

print("\n=== Output ===")
print(response)
print("\n=== Time ===")
print(f"{end - start:.2f} s")