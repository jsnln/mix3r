# Run trellis and pi3 blocks fully in parallel

from typing import List, Optional, Union, Dict, Tuple, Callable, Any
import numpy as np
import torch

from safetensors.torch import load_file, save_file
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .trellis_modules.modules.transformer import AbsolutePositionEmbedder
from .trellis_modules.modules.spatial import patchify, unpatchify
from .pi3_modules.layers.transformer_head import TransformerDecoder, LinearPts3d
from .pi3_modules.layers.camera_head import CameraHead
from .pi3_modules.layers.pos_embed import RoPE2D, PositionGetter
from .mix3r_core_blocks import Mix3RTransformer, PoseHead, Mix3RBlockTypeA, Mix3RBlockTypeB, Mix3RBlockTypeC
from rich import print

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.

        Args:
            t: a 1-D Tensor of N indices, one per batch element.
                These may be fractional.
            dim: the dimension of the output.
            max_period: controls the minimum frequency of the embeddings.

        Returns:
            an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class Mix3RCoreModel(nn.Module):
    def __init__(self,
                 pi3_patch_size: int = 14,
                 model_channels: int = 1024,
                 tls_resolution: int = 16,
                 sigma_min: float = 1e-5):
        super().__init__()

        self.sigma_min = sigma_min
        pe_mode = 'ape'
        self.tls_resolution = tls_resolution
        self.t_embedder = TimestepEmbedder(model_channels)
        self.pi3_patch_size = pi3_patch_size

        ### positional embedding
        # APE for 3D
        if pe_mode == "ape":
            pos_embedder = AbsolutePositionEmbedder(model_channels, 3)
            coords = torch.meshgrid(*[torch.arange(res, device=self.device) for res in [self.tls_resolution] * 3], indexing='ij')
            coords = torch.stack(coords, dim=-1)
            coords_flat = coords.reshape(-1, 3)
            pos_emb = pos_embedder(coords_flat)
            self.register_buffer("pos_emb", pos_emb)    # [4096, 1024]

        # rope for 2D
        self.pos_type = 'rope100'
        self.rope=None
        if self.pos_type.startswith('rope'): # eg rope100
            if RoPE2D is None: raise ImportError("Cannot find cuRoPE2D, please install it following the README instructions")
            freq = float(self.pos_type[len('rope'):])
            self.rope = RoPE2D(freq=freq)
            self.position_getter = PositionGetter()
        else:
            raise NotImplementedError

        # trellis branch input tokenizer
        self.tls_input_layer = nn.Linear(8, model_channels)   # abs coords dim + patch dim
        self.tls_out_layer = nn.Linear(model_channels, 8)

        # Pi3 register tokens
        num_register_tokens = 5
        dec_embed_dim = 1024
        self.patch_start_idx = num_register_tokens
        self.register_token = nn.Parameter(torch.randn(1, 1, num_register_tokens, dec_embed_dim))

        # alignment transform token
        self.atf_token = nn.Parameter(torch.randn(1, 1, dec_embed_dim))

        # core mixed transformer
        self.mot_transformer = Mix3RTransformer(self.rope)

        # pi3 decoder
        self.point_decoder = TransformerDecoder(
            in_dim=2*dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=1024,
            rope=self.rope,
        )
        self.point_head = LinearPts3d(patch_size=14, dec_embed_dim=1024, output_dim=3)

        # pi3 camera decoder
        self.camera_decoder = TransformerDecoder(
            in_dim=2*dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,                # 8
            out_dim=512,
            rope=self.rope,
            use_checkpoint=False
        )
        self.camera_head = CameraHead(dim=512)

        # transform
        self.atf_head = PoseHead(dim=dec_embed_dim)

        self.initialize_weights()

        self.freeze_parameters()
        self.activate_trainable_parameters()

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.mot_transformer.blocks:
            if hasattr(block, 'trel_adaLN_modulation'):
                nn.init.constant_(block.trel_adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.trel_adaLN_modulation[-1].bias, 0)

        # init input projection layers
        nn.init.xavier_uniform_(self.tls_input_layer.weight)
        nn.init.constant_(self.tls_input_layer.bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.tls_out_layer.weight, 0)
        nn.init.constant_(self.tls_out_layer.bias, 0)

        nn.init.constant_(self.atf_head.fc_s.weight, 0.0)
        nn.init.constant_(self.atf_head.fc_s.bias, 0.0)

        nn.init.constant_(self.atf_head.fc_t.weight, 0.0)
        nn.init.constant_(self.atf_head.fc_t.bias, 0.0)

        # pi3 register tokens
        nn.init.normal_(self.register_token, std=1e-6)

        # Global transform token
        nn.init.normal_(self.atf_token, std=1e-6)

    def freeze_parameters(self):
        # freeze parameters
        self.requires_grad_(False)
        self.eval()
        
    def activate_trainable_parameters(self):
        """
        This version only activates newly added weights
        """
        self.atf_token.requires_grad_(True)
        self.atf_head.requires_grad_(True).train()

        for block in self.mot_transformer.blocks:
            if isinstance(block, Mix3RBlockTypeB):
                block.atf_norm1.requires_grad_(True).train()
                block.atf_norm2.requires_grad_(True).train()
                block.atf_norm3.requires_grad_(True).train()
                block.atf_cross_attn.requires_grad_(True).train()
                block.atf_mlp.requires_grad_(True).train()
                block.atf_adaLN_modulation.requires_grad_(True).train()
                block.tls_cross_attn.requires_grad_(True).train()
                block.mix_atftls_attn.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_qkv.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_q_rms_norm.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_k_rms_norm.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_out.requires_grad_(True).train()
            
            elif isinstance(block, Mix3RBlockTypeC):
                block.atf_norm1.requires_grad_(True).train()
                block.atf_norm2.requires_grad_(True).train()
                block.atf_norm3.requires_grad_(True).train()
                block.atf_mlp.requires_grad_(True).train()
                block.atf_adaLN_modulation.requires_grad_(True).train()
                block.mix_atftls_attn.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_qkv.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_q_rms_norm.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_k_rms_norm.requires_grad_(True).train()
                # block.mix_atftls_attn.atf_out.requires_grad_(True).train()
                block.mix_all_attn.requires_grad_(True).train()
                # block.mix_all_attn.atf_qkv.requires_grad_(True).train()
                # block.mix_all_attn.atf_proj.requires_grad_(True).train()
                # block.mix_all_attn.atf_q_norm.requires_grad_(True).train()
                # block.mix_all_attn.atf_k_norm.requires_grad_(True).train()
                # block.mix_all_attn.tls_qkv.requires_grad_(True).train()
                # block.mix_all_attn.tls_proj.requires_grad_(True).train()
                # block.mix_all_attn.tls_q_norm.requires_grad_(True).train()
                # block.mix_all_attn.tls_k_norm.requires_grad_(True).train()

    def forward(self, data_batch: dict):
        """
        data_batch['sha256']:       list of sha256s (str)
        data_batch['view_ids']:     list of lists of views
        data_batch['tls_lat']:      [B, 8, 16, 16, 16]
        data_batch['rgb_images']:   [B, V, 3, H, W]
        data_batch['xyz_images']:   [B, V, 3, H, W]
        data_batch['xyz_masks']:    [B, V, H, W]
        data_batch['cam_c2ws']:     [B, V, 4, 4]
        data_batch['pi3_dino_tokens']:   [B, V, 1369, 1024]

        By default, H = W = 518
        """
        tls_code_0:   torch.Tensor = data_batch['tls_lat']            # [B, 8, 16, 16, 16]

        # diffuse:
        # x_t = (1 - t) * x_0 + (sigma_min + (1 - sigma_min) * t) * noise
        sigma_min = self.sigma_min
        t = self.sample_t_train_time(tls_code_0.shape[0]).to(tls_code_0.device).float()
        
        # diffuse tls_code [B, 8, 16, 16, 16]
        tls_code_noise = torch.randn_like(tls_code_0)
        t_for_tls_code = t[:, None, None, None, None]
        tls_code_t = (1 - t_for_tls_code) * tls_code_0 \
                  + (sigma_min + (1 - sigma_min) * t_for_tls_code) * tls_code_noise
        gt_tls_velo = (1 - sigma_min) * tls_code_noise - tls_code_0

        # pi3 dino tokens: [B, V, 1369, 1024]
        pi3_x = data_batch['pi3_dino_tokens']
        B, V, T, D = pi3_x.shape

        # t_for_mod:      [B]
        # t_for_mod = torch.tensor([1000 * t] * tls_code_t.shape[0], device=tls_code_t.device, dtype=torch.float32)
        t_for_mod = 1000 * t 
        pred_tls_velo, local_xyz_img, pred_c2ws, world_xyz_img, align_pose, align_scale = self.predict_velocity_points_cams(tls_code_t, pi3_x, t_for_mod)
        # pred_tls_velo:     [B, 8, 16, 16, 16]
        # local_points:     [B, V, H, W, 3]
        # camera_poses:     [B, V, 4, 4] (c2w)
        # world_points:     [B, V, H, W, 3]
        # pose:             [B, 4, 4]
        # scale:            [B, 1]

        world_xyz_img_aligned = torch.einsum('bij,bvhwj->bvhwi', align_pose[:, :3, :3], world_xyz_img) + align_pose[:, :3, 3][:, None, None, None]  # [B, V, H, W, 3]
        world_xyz_img_aligned = world_xyz_img_aligned * align_scale[:, None, None, None]
        world_xyz_img_aligned = world_xyz_img_aligned.permute(0, 1, 4, 2, 3)

        model_output = {
            'gt_tls_velo'  : gt_tls_velo,
            'pred_tls_velo': pred_tls_velo,
            'world_xyz_img_aligned': world_xyz_img_aligned, # [B, V, 3, H, W], to be consistent with data_batch['xyz_images']
            't': t,     # [B,]
        }
        return model_output

    def predict_velocity_points_cams(self,
                                     tls_x: torch.Tensor,
                                     pi3_x: torch.Tensor,
                                     t: torch.Tensor,
                                     return_pi3_tokens=False) -> torch.Tensor:
        """
        tls_x:   [B, 8, 16, 16, 16]
        pi3_x:   [B, V, 1369, 1024]
        t:      [B]
        """
        assert [*tls_x.shape] == [tls_x.shape[0], 8, 16, 16, 16], \
                f"Input shape mismatch, got {tls_x.shape}, expected {[tls_x.shape[0], 8, 16, 16, 16]}"

        H = 518
        W = 518
        B, V, _, D = pi3_x.shape

        ### get ss tokens
        # x: [B=4, C=8, H=16, W=16, D=16]
        with torch.amp.autocast(device_type="cuda", enabled=False):
            tls_h = patchify(tls_x, patch_size=1)   # [B=4, C=8, H=16, W=16, D=16]
            tls_h = tls_h.view(*tls_h.shape[:2], -1).permute(0, 2, 1).contiguous()     # [4, 4096, 8]
            tls_h = self.tls_input_layer(tls_h)      # linear: [B, 4096, 8] => [B, 4096, 1024]
            tls_h = tls_h + self.pos_emb[None]      # [4, 4096, 1024] + [4096, 1024] => [4, 4096, 1024]
            t_emb = self.t_embedder(t)            # [4, 1024]

        # tf token
        atf_h = self.atf_token.expand(B, -1, -1)  # [B, 1, 1024]

        # get im tokens
        register_token = self.register_token.repeat(B, V, 1, 1).reshape(B, V, *self.register_token.shape[-2:])   # [B, V, 5, 1024]
        pi3_h = torch.cat([register_token, pi3_x], dim=-2)    # [B, V, 5+1369, 1024]
        # pi3_x is the x_norm_patchtokens for dino, not the same as the tokens for trellis conditioning

        # get rope pos
        if self.pos_type.startswith('rope'):
            pos = self.position_getter(B*V, H//self.pi3_patch_size, W//self.pi3_patch_size, pi3_h.device).reshape(B, V, -1, 2)

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B, V, self.patch_start_idx, 2, device=pi3_h.device, dtype=pos.dtype)   # [B, V, 5, 2]
            pos = torch.cat([pos_special, pos], dim=-2)     # [B, V, 5+1369, 2]
        
        pi3_last_layers = []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for blockid, block in enumerate(self.mot_transformer.blocks):
                # atf_h:   [B, 1, 1024]
                # tls_h:   [B, 4096, 1024]
                # pi3_h:   [B, V, 5+1369, 1024]
                # t_emb:  [B, 1024]
                # dino_context:   [B, V*1374, 1024]
                # pos:    [B, V, 1374, 2]
                atf_h, tls_h, pi3_h = block(atf_h, tls_h, pi3_h, t_emb, pos) # [B, 4096, 1024] and [B, V, 1374, 1024]
                
                # use the last two layers from pi3
                if blockid + 1 in [len(self.mot_transformer.blocks) - 1, len(self.mot_transformer.blocks)]:
                    pi3_last_layers.append(pi3_h.reshape(B*V, -1, D))

        pi3_out_tokens = torch.cat([pi3_last_layers[0], pi3_last_layers[1]], dim=-1)  # [B*V, T, 2048]
        pi3_out_pos = pos.reshape(B*V, -1, 2)

        point_tokens = self.point_decoder(pi3_out_tokens, xpos=pi3_out_pos)
        camera_tokens = self.camera_decoder(pi3_out_tokens, xpos=pi3_out_pos)

        # get output tokens
        with torch.amp.autocast(device_type="cuda", enabled=False):
            tls_h = F.layer_norm(tls_h, tls_h.shape[-1:])
            tls_h = self.tls_out_layer(tls_h)

            tls_h = tls_h.permute(0, 2, 1).view(tls_h.shape[0], tls_h.shape[2], *[self.tls_resolution] * 3)
            tls_lat_velocity = unpatchify(tls_h, patch_size=1).contiguous()    # this is predicted tls_latent velocity
            # tls_h: [B, 8, 16, 16, 16]

            # local points
            point_tokens = point_tokens.float()
            ret = self.point_head([point_tokens[:, self.patch_start_idx:]], (H, W)).reshape(B, V, H, W, -1)
            xy, z = ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points = torch.cat([xy * z, z], dim=-1)

            # camera
            camera_tokens = camera_tokens.float()
            camera_poses = self.camera_head(camera_tokens[:, self.patch_start_idx:], H // self.pi3_patch_size, W // self.pi3_patch_size).reshape(B, V, 4, 4)

            # unproject local points using camera poses
            local_points_homog = torch.cat([local_points, torch.ones_like(local_points[..., :1])], dim=-1)
            world_points = torch.einsum('bnij, bnhwj -> bnhwi', camera_poses, local_points_homog)[..., :3]

            # global pose
            pose, scale = self.atf_head(atf_h)

        if return_pi3_tokens:
            return tls_lat_velocity, local_points, camera_poses, world_points, pose, scale, pi3_out_tokens

        return tls_lat_velocity, local_points, camera_poses, world_points, pose, scale

    def sample_t_train_time(self, batch_size: int) -> torch.Tensor:
        """
        Mixture of Logit-normal sampling. Taken from FlowMatchingTrainer in trellis/trainers/flow_matching/flow_matching.py
        """
        sample_large_t = (np.random.rand() < 0.5)
        if sample_large_t:
            t = torch.sigmoid(torch.randn(batch_size) * 1.0 + 1.0)  # samples near 0.74
        else:
            t = torch.sigmoid(torch.randn(batch_size) * 1.0 - 1.0)  # samples near 0.26
        return t
    
    @torch.no_grad()
    def regroup_pretrained_weights(self, pi3_weights, trellis_weights):
        """
        Regroup pretrained weights from trellis and pi3.
        """
        def group_weights_by_prefix(weights, prefix):
            # if prefix indicates a module, we add an additional '.' to match the module name
            module_weights = {k[len(prefix)+1:]: v for k, v in weights.items() if k.startswith(prefix + '.')}
            
            # if no weights are collected
            # case 1) the prefix may indicate a parameter, not a model
            # case 2) it is a parameter-less model
            if len(module_weights) == 0:
                if prefix in weights:   # case 1
                    module_weights = weights[prefix]
                else:                   # case 2
                    module_weights = {}
            return module_weights
        
        def get_module_recursive(cur_obj, name):
            split_name = name.split('.')
            if len(split_name) == 1:
                return getattr(cur_obj, split_name[0])
            cur_obj = get_module_recursive(cur_obj, split_name[0])
            return get_module_recursive(cur_obj, '.'.join(split_name[1:]))

        pretrained_weights = {
            'trellis': trellis_weights,
            'pi3': pi3_weights,
        }

        # [old_prefix, new_prefix, source_model]
        prefix_mapping = [
            ('input_layer', 'tls_input_layer', 'trellis'),
            ('out_layer', 'tls_out_layer', 'trellis'),
            ('t_embedder', 't_embedder', 'trellis'),
            ('register_token', 'register_token', 'pi3'),
            ('point_decoder', 'point_decoder', 'pi3'),
            ('point_head', 'point_head', 'pi3'),
            ('camera_decoder', 'camera_decoder', 'pi3'),
            ('camera_head', 'camera_head', 'pi3'),
            # NOTE weight correspondences for mot_transformer are generated below
            # ('decoder.0', 'mot_transformer.blocks.0.pi3_block', 'pi3'),
            # ('blocks.0', 'mot_transformer.blocks.1.trellis_block', 'trellis'),
        ]
        pi3_suffixes  = ['norm1', 'attn', 'ls1', 'norm2', 'mlp', 'ls2']
        trel_suffixes = ['norm1', 'norm2', 'norm3', 'self_attn', 'cross_attn', 'mlp', 'adaLN_modulation']
        for blockid, (pi3_blockid, trellis_blockid) in enumerate(self.mot_transformer.block_index_mapping):
            for pi3_suffix in pi3_suffixes:
                prefix_mapping.append((f'decoder.{pi3_blockid}.{pi3_suffix}',
                                        f'mot_transformer.blocks.{blockid}.pi3_{pi3_suffix}',
                                        'pi3'))
            if trellis_blockid >= 0:
                for trel_suffix in trel_suffixes:
                    prefix_mapping.append((f'blocks.{trellis_blockid}.{trel_suffix}',
                                        f'mot_transformer.blocks.{blockid}.tls_{trel_suffix}',
                                        'trellis'))

            # for global blocks, additionally initialize mix_attn weights from pi3 block
            if blockid % 2 == 1:
                prefix_mapping.append((f'decoder.{pi3_blockid}.attn.qkv',
                    f'mot_transformer.blocks.{blockid}.mix_all_attn.pi3_qkv', 'pi3'))
                prefix_mapping.append((f'decoder.{pi3_blockid}.attn.proj',
                    f'mot_transformer.blocks.{blockid}.mix_all_attn.pi3_proj', 'pi3'))
                prefix_mapping.append((f'decoder.{pi3_blockid}.attn.q_norm',
                    f'mot_transformer.blocks.{blockid}.mix_all_attn.pi3_q_norm', 'pi3'))
                prefix_mapping.append((f'decoder.{pi3_blockid}.attn.k_norm',
                    f'mot_transformer.blocks.{blockid}.mix_all_attn.pi3_k_norm', 'pi3'))
                
            if trellis_blockid >= 0:
                prefix_mapping.append((f'blocks.{trellis_blockid}.self_attn.to_qkv',
                    f'mot_transformer.blocks.{blockid}.mix_atftls_attn.tls_qkv', 'trellis'))
                prefix_mapping.append((f'blocks.{trellis_blockid}.self_attn.to_out',
                    f'mot_transformer.blocks.{blockid}.mix_atftls_attn.tls_out', 'trellis'))
                prefix_mapping.append((f'blocks.{trellis_blockid}.self_attn.q_rms_norm',
                    f'mot_transformer.blocks.{blockid}.mix_atftls_attn.tls_q_rms_norm', 'trellis'))
                prefix_mapping.append((f'blocks.{trellis_blockid}.self_attn.k_rms_norm',
                    f'mot_transformer.blocks.{blockid}.mix_atftls_attn.tls_k_rms_norm', 'trellis'))
                
                

        matched_keys = []

        # tls_input_layer
        for old_prefix, new_prefix, source_model in prefix_mapping:
            module_weights = group_weights_by_prefix(pretrained_weights[source_model], old_prefix)
            
            try:
                module: torch.nn.Module = get_module_recursive(self, new_prefix)
            except:
                print(f'[WARNING] module {new_prefix} not found. Maybe it is removed by you?')
                continue
            # print(f'trying to load weights for {new_prefix} from {old_prefix}')

            # indicating this is a parameter, and we should just copy weights
            if isinstance(module_weights, torch.Tensor):
                assert isinstance(module, torch.nn.Parameter)
                module[:] = module_weights
                status = 'Parameter successfully copied'
                print(f'[Regroup]({source_model}) {old_prefix} => {new_prefix}: {status}')
                matched_keys.extend([new_prefix])
            else:
                assert isinstance(module, torch.nn.Module)
                status = module.load_state_dict(module_weights, strict=False)
                print(f'[Regroup]({source_model}) {old_prefix} => {new_prefix}: {status}')
                matched_keys.extend([new_prefix + '.' + k for k in module_weights.keys()])

        return matched_keys
        