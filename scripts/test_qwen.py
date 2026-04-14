from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
import torch

model_path = "/home/zhao/projects/qwen-deploy/models/Qwen3.5-4B"

print("Loading processor...")
processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True
)

print("Loading model...")
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True,
)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "请用三句话介绍什么是大语言模型。"}
        ],
    }
]

def run_test(enable_thinking_value, title):
    print(f"\n===== {title} =====")

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking_value,
    )

    inputs = processor(
        text=[text],
        return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    print("Generating...")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
        )

    prompt_len = inputs["input_ids"].shape[1]
    new_ids = output[:, prompt_len:]
    reply = processor.batch_decode(new_ids, skip_special_tokens=True)[0]

    print("\n=== Output ===")
    print(reply)


run_test(False, "不思考模式")
run_test(True, "思考模式")