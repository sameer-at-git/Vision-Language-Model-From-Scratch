from typing import Optional, Tuple
import torch
import torch.nn as nn

class SiglipVisionConfig:
    def __init__(
            self,
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            num_channels=3,
            image_size=224,
            patch_size=16,
            layer_norm_eps=1e-6,
            attention_dropout=0.0,
            num_image_tokens: int = None,
            **kwargs
    ):
        super.__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels= num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.layer_norm_eps = layer_norm_eps
        self.num_image_tokens = num_image_tokens

class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config : SiglipVisionConfig):
        super.__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_Size = self.patch_size,
            stride = self.patch_size,
            padding="valid",
        )

        self.num_patches = (self.image_size//self.patch_size) ** 2
        self.num_positions = self.num_patches
        self.postion_embeddings = nn.Embeddings(self.num_positions,self.embed_dim)
        self.register_buffer(
            "position_ids",
            torch.arange(self.num_positions).expand((1,-1)),
            persistent = False
        )
################Day-2 start form here
    def forward(self,pixel_values: torch.FloatTensor) -> torch.Tensor:
        pass

class SiglipVisionTransformer(nn.Module):
    def __init__(self,config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps = config.layer_norm_eps)

    def forward(self,pixel_value: torch.Tensor) -> torch.Tensor:
        # pixel_values : [Batch_Size, Channels,H,W] --> [batch_size,num_patches,embed_Dim]
        hidden_states = self.embeddings(pixel_value)
        last_hidden_state = self.encoder(inputs_embeds = hidden_states)
        last_hidden_state = self.post_layernorm(last_hidden_state)
        return last_hidden_state
    
class SiglipVisionModel(nn.Module):
    def __init__(self,config: SiglipVisionConfig):
        super.__init__()
        self.config = config
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self,pixel_value) -> Tuple:
        # from batch size, channels, height, width --> batch size, num patches, embed dimension
        return self.vision_model(pixel_value= pixel_value)
    




