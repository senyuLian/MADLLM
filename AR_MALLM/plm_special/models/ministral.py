from transformers.models.ministral.modeling_ministral import MinistralModel as TransformersMinistralModel

from plm_special.models.llama import _layers_to_run


class MinistralModel(TransformersMinistralModel):
    """Hugging Face Ministral with optional intermediate-layer exit."""

    def forward(self, *args, stop_layer_idx=-1, **kwargs):
        layer_count = len(self.layers)
        layers_to_run = _layers_to_run(layer_count, stop_layer_idx)
        kwargs['use_cache'] = False

        if layers_to_run == layer_count:
            return super().forward(*args, **kwargs)

        original_layer_count = self.config.num_hidden_layers
        self.config.num_hidden_layers = layers_to_run
        try:
            return super().forward(*args, **kwargs)
        finally:
            self.config.num_hidden_layers = original_layer_count
