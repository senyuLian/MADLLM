import torch
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights


TARGET_MODULES = {
    'llama': ["q_proj", "v_proj"],
    'mistral': ["q_proj", "v_proj"],
    'opt': ["q_proj", "v_proj"],
    # GPT-2 uses one fused Conv1D projection for query/key/value.
    'gpt2': ["c_attn"],
    't5-lm': ["q", "v"]
}


def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


def peft_model(plm, plm_type, rank, print_trainable=False, task_type=TaskType.FEATURE_EXTRACTION):
    if rank <= 0:
        raise ValueError('LoRA rank must be a positive integer')
    for param in plm.parameters():
        param.requires_grad = False
        if param.ndim == 1:
            param.data = param.data.to(torch.float32)

    plm.gradient_checkpointing_enable()
    plm.enable_input_require_grads()

    config = LoraConfig(
        r=rank,
        lora_alpha=32,
        target_modules=TARGET_MODULES[plm_type],
        lora_dropout=0.05,
        bias="none",
        task_type=task_type,
        fan_in_fan_out=plm_type == 'gpt2',
    )

    model = get_peft_model(plm, config)
    if print_trainable:
        print_trainable_parameters(model)
    return model


def load_peft_adapter(model, model_dir, adapter_name='default'):
    """Load weights into an adapter that already exists on ``model``."""
    adapter_state = load_peft_weights(model_dir, device='cpu')
    return set_peft_model_state_dict(
        model,
        adapter_state,
        adapter_name=adapter_name,
    )

