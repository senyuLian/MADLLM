from transformers.models.llama.modeling_llama import LlamaModel as TransformersLlamaModel


def _layers_to_run(layer_count, stop_layer_idx):
    """Translate a Python-style layer index into an inclusive layer count."""
    if not -layer_count <= stop_layer_idx < layer_count:
        raise IndexError('stop_layer_idx must identify an existing transformer layer')
    resolved_index = stop_layer_idx if stop_layer_idx >= 0 else layer_count + stop_layer_idx
    return resolved_index + 1


class LlamaModel(TransformersLlamaModel):
    """Hugging Face Llama with optional intermediate-layer exit."""

    def forward(self, *args, stop_layer_idx=-1, **kwargs):
        layer_count = len(self.layers)
        layers_to_run = _layers_to_run(layer_count, stop_layer_idx)
        kwargs['use_cache'] = False

        if layers_to_run == layer_count:
            return super().forward(*args, **kwargs)

        # The pinned upstream implementation slices ``self.layers`` using this
        # config value. Changing only the loop bound preserves registered
        # modules, device placement, and LoRA wrappers during the forward pass.
        original_layer_count = self.config.num_hidden_layers
        self.config.num_hidden_layers = layers_to_run
        try:
            return super().forward(*args, **kwargs)
        finally:
            self.config.num_hidden_layers = original_layer_count
