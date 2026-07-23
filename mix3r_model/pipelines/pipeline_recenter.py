# Based on https://github.com/microsoft/TRELLIS/blob/main/trellis/pipelines/base.py

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as thF
from safetensors.torch import load_file
import copy
from typing import List
from PIL import Image
from tqdm import tqdm

from dataclasses import dataclass
from loguru import logger

from ..mix3r_core_model import Mix3RCoreModel
from ..trellis_modules import models as trellis_models
from einops import rearrange
from mix3r_model.trellis_modules.modules import sparse as sp
from ..trellis_modules.models.structured_latent_flow import MaskedSLatFlowModel
from ..pi3_modules.pi3 import Pi3

from cvcg_utils.misc.vis_utils import get_voxel_visualization, gen_camera_set_visualization
from cvcg_utils.mesh import write_ply
from cvcg_utils.image import write_rgb, write_rgb_exr, write_grayscale
from cvcg_utils.uv.posmap2normal import Posmap2Normal
from mix3r_model.trellis_modules.utils.render_utils import render_frames, yaw_pitch_r_fov_to_extrinsics_intrinsics
from cvcg_utils.render.camera import UnifiedCamera, DRTKCamera
from ..utils import local_xyz_img_to_K_lstsq, RecordedImgTransform, get_pervoxel_point_count, get_pervoxel_point_count_chunks



def render_multiview(sample, extrinsics, intrinsics, resolution, bg_color, ssaa):
    render_res = render_frames(sample, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': bg_color, 'ssaa': ssaa})
    return render_res


@dataclass
class Stage1Output:
    coords: torch.Tensor    # integer voxel coordinates 0~63


class Pipeline:
    def __init__(self, models: dict[str, nn.Module] = None):
        if models is None:
            return
        
        logger.info('Init Mix3R modules...')
        self.models = models
        for model in self.models.values():
            model.requires_grad_(False)
            model.eval()
        logger.info(f'Mix3R initialized, submodules include: {list(self.models.keys())}')

        # ImageNet normalization
        self.rgb_mean = torch.tensor([0.485, 0.456, 0.406])
        self.rgb_std  = torch.tensor([0.229, 0.224, 0.225])

        self.steps_stage_1 = 50
        self.steps_stage_2 = 25
        self.rescale_t = 3.0
        self.sigma_min = 1e-5
        self.cfg_interval = [0.5, 1.0]
        self.cfg_strength = 3.0

        slat_normalization = {
            "mean": [
                -2.1687545776367188,
                -0.004347046371549368,
                -0.13352349400520325,
                -0.08418072760105133,
                -0.5271206498146057,
                0.7238689064979553,
                -1.1414450407028198,
                1.2039363384246826
            ],
            "std": [
                2.377650737762451,
                2.386378288269043,
                2.124418020248413,
                2.1748552322387695,
                2.663944721221924,
                2.371192216873169,
                2.6217446327209473,
                2.684523105621338
            ]
        }
        self.slat_std = torch.tensor(slat_normalization['std'])[None]
        self.slat_mean = torch.tensor(slat_normalization['mean'])[None]


    @property
    def device(self):
        return self.models['mix3r_core'].device
    
    def to(self, device: torch.device) -> None:
        for model in self.models.values():
            model.to(device)

    def cuda(self) -> None:
        self.to(torch.device("cuda"))

    def cpu(self) -> None:
        self.to(torch.device("cpu"))


    @staticmethod
    def from_pretrained(mix3r_path: str,
                        trellis_path: str='microsoft/TRELLIS-image-large',
                        dinov2_path: str='facebookresearch/dinov2',
                        pi3_path: str='yyfz233/Pi3',) -> "Pipeline":
        """
        Load a pretrained model.
        """
        import os
        import json

        _models = {}

        ### Mix3R core weights
        logger.info('Loading Mix3R weights...')
        mix3r_core_weights = load_file(mix3r_path)
        mix3r_core_model = Mix3RCoreModel()
        mix3r_core_model.load_state_dict(mix3r_core_weights)
        _models['mix3r_core'] = mix3r_core_model
        logger.info('Mix3R loaded')

        ### init Trellis
        logger.info('Loading Trellis modules...')
        is_local = os.path.exists(f"{trellis_path}/pipeline.json")
        if is_local:
            config_file = f"{trellis_path}/pipeline.json"
        else:
            from huggingface_hub import hf_hub_download
            config_file = hf_hub_download(trellis_path, "pipeline.json")

        with open(config_file, 'r') as f:
            required_trellis_models = json.load(f)['args']['models']
            del required_trellis_models['sparse_structure_flow_model']  # don't need this
            
        for k, v in required_trellis_models.items():
            print(k)
            try:
                _models[k] = trellis_models.from_pretrained(f"{trellis_path}/{v}")
            except:
                _models[k] = trellis_models.from_pretrained(v)

        # init an additional trellis model
        slat_flow_model = MaskedSLatFlowModel(
            resolution=64,
            in_channels=8,
            out_channels=8,
            model_channels=1024,
            cond_channels=1024,
            num_blocks=24,
            num_heads=16,
            mlp_ratio=4,
            patch_size=2,
            num_io_res_blocks=2,
            io_block_channels=[128],
            pe_mode="ape",
            qk_rms_norm=True,
            use_fp16=True,
        )
        slat_flow_weights = load_file(f'{trellis_path}/ckpts/slat_flow_img_dit_L_64l8p2_fp16.safetensors')
        status = slat_flow_model.load_state_dict(slat_flow_weights, strict=True)
        logger.info('All Trellis modules loaded')
        _models['masked_slat_flow'] = slat_flow_model

        ### init DINOv2
        # NOTE This DINOv2 is for the trellis branch
        logger.info('Loading DINOv2...')
        if os.path.exists(dinov2_path): # local
            dinov2_model = torch.hub.load(dinov2_path, 'dinov2_vitl14_reg', pretrained=True, source='local')
        else:
            dinov2_model = torch.hub.load(dinov2_path, 'dinov2_vitl14_reg', pretrained=True)
        dinov2_model.eval()
        _models['dinov2'] = dinov2_model
        # transform = transforms.Compose([
        #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        # ])
        # image_cond_model_transform = transform
        logger.info('DINOv2 loaded')


        ### init Pi3
        # NOTE Pi3's DINOv2 has different weights from the original pretrained DINOv2, so we must load it separately
        logger.info('Loading Pi3...')
        pi3_model = Pi3.from_pretrained(pi3_path)
        pi3_dinov2_model = copy.deepcopy(pi3_model.encoder)
        del pi3_model   # not needed anymore
        _models['pi3_dinov2'] = pi3_dinov2_model
        logger.info('Pi3 loaded')

        new_pipeline = Pipeline(_models)
        # new_pipeline._pretrained_args = args
        return new_pipeline

    def get_image_transform(self, image: np.ndarray, mask: np.ndarray, margin_ratio: float, target_size: int, recenter: bool=False):
        assert len(image.shape) == 3
        assert len(mask.shape) == 2
        assert image.shape[:2] == mask.shape
        
        h0, w0 = image.shape[:2]

        bbox = np.argwhere(mask > 0.8 * 255)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])   # 
        
        if recenter:
            center = int((bbox[0] + bbox[2]).item() // 2), int((bbox[1] + bbox[3]).item() // 2)
            size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            size = int(size * margin_ratio)
            # pil format bbox
            bbox = center[0] - size / 2, center[1] - size / 2, center[0] + size / 2, center[1] + size / 2   # left, upper, right, lower
            
        else:
            center = w0 / 2, h0 / 2
            size = max(
                abs(bbox[0] - center[0]),
                abs(bbox[2] - center[0]),
                abs(bbox[1] - center[1]),
                abs(bbox[3] - center[1]),
            ) * 2
            size = int(size * margin_ratio)
            # pil format bbox
            bbox = center[0] - size / 2, center[1] - size / 2, center[0] + size / 2, center[1] + size / 2   # left, upper, right, lower

        # convert to margins
        left = bbox[0]
        right = w0 - bbox[2]
        top = bbox[1]
        bottom = h0 - bbox[3]

        return RecordedImgTransform({'left': left, 'right': right, 'top': top, 'bottom': bottom}, (image.shape[1], image.shape[0]), (target_size, target_size))

    @torch.no_grad()
    def preprocess_images(self, images: List[np.ndarray], masks: List[np.ndarray]=None, recenter=True):
        """
        images: list of np.uint8 images, [H, W, 3] or [H, W, 4]
        masks: list of np.uint8 masks, [H, W]

        out:

        images_wbg_th: torch.Tensor: [B=1, V, 3, H, W], white background (for Pi3)
        images_bbg_th: torch.Tensor: [B=1, V, 3, H, W], black background (for Trellis)
        masks: torch.Tensor: [B=1, V, H, W], for camera estimation

        range: [0, 1]
        """

        # validate inputs
        
        _images = []
        _masks = []
        if masks is None:
            for img_rgba in images:
                assert len(img_rgba.shape) == 3
                assert img_rgba.shape[-1] == 4
                img, msk = img_rgba[..., :3], img_rgba[..., 3]
                _images.append(img)
                _masks.append(msk)

        else:
            for img, msk in zip(images, masks):
                assert len(img.shape) == 3
                assert len(msk.shape) == 2
                assert img.shape[:2] == msk.shape[:2]
                _images.append(img)
                _masks.append(msk)

        # preprocess
        s1_transforms = []
        s2_transforms = []
        s1_images_wbg = []
        s2_images_bbg = []
        s1_masks = []
        s2_masks = []

        for img, msk in zip(_images, _masks):

            # Get transforms
            s1_transform = self.get_image_transform(img, msk, 2.0, 518, recenter=recenter)
            s2_transform = self.get_image_transform(img, msk, 1.1, 518, recenter=True)

            s1_transforms.append(s1_transform)
            s2_transforms.append(s2_transform)

            # Get images
            img_wbg = np.clip((img / 255.0) * (msk[..., None] / 255.0) + (1.0 - (msk[..., None] / 255.0)), 0, 1)
            img_wbg_th = torch.from_numpy(img_wbg).float().permute(2,0,1)
            img_wbg_s1 = s1_transform.apply_to_tensor(img_wbg_th[None], {'mode': 'bilinear', 'padding_mode': 'border'}).squeeze(0)
            s1_images_wbg.append(img_wbg_s1)
            
            img_bbg = np.clip((img / 255.0) * (msk[..., None] / 255.0), 0, 1)
            img_bbg_th = torch.from_numpy(img_bbg).float().permute(2,0,1)
            img_bbg_s2 = s2_transform.apply_to_tensor(img_bbg_th[None], {'mode': 'bilinear', 'padding_mode': 'border'}).squeeze(0)
            s2_images_bbg.append(img_bbg_s2)

            # Get masks
            msk_th = torch.from_numpy(msk) > 0.5
            msk_s1 = s1_transform.apply_to_tensor(msk_th[None, None], {'mode': 'nearest'}).squeeze(0).squeeze(0)
            msk_s2 = s2_transform.apply_to_tensor(msk_th[None, None], {'mode': 'nearest'}).squeeze(0).squeeze(0)
            s1_masks.append(msk_s1)
            s2_masks.append(msk_s2)

        s1_images_wbg = torch.stack(s1_images_wbg, 0).unsqueeze(0)
        s2_images_bbg = torch.stack(s2_images_bbg, 0).unsqueeze(0)
        
        s1_masks = torch.stack(s1_masks, 0)
        s2_masks = torch.stack(s2_masks, 0)
        
        return s1_images_wbg.to(self.device), s2_images_bbg.to(self.device), s1_masks.to(self.device), s2_masks.to(self.device), s1_transforms, s2_transforms

    @torch.no_grad()
    def preprocess_images_given_transform(self, bg_color, transforms: List[RecordedImgTransform], images: List[np.ndarray], masks: List[np.ndarray]=None):
        """
        images: list of np.uint8 images, [H, W, 3] or [H, W, 4]
        masks: list of np.uint8 masks, [H, W]

        out:

        images_wbg_th: torch.Tensor: [B=1, V, 3, H, W], white background (for Pi3)
        images_bbg_th: torch.Tensor: [B=1, V, 3, H, W], black background (for Trellis)
        masks: torch.Tensor: [B=1, V, H, W], for camera estimation

        range: [0, 1]
        """

        # validate inputs
        
        _images = []
        _masks = []
        if masks is None:
            for img_rgba in images:
                assert len(img_rgba.shape) == 3
                assert img_rgba.shape[-1] == 4
                img, msk = img_rgba[..., :3], img_rgba[..., 3]
                _images.append(img)
                _masks.append(msk)

        else:
            for img, msk in zip(images, masks):
                assert len(img.shape) == 3
                assert len(msk.shape) == 2
                assert img.shape[:2] == msk.shape[:2]
                _images.append(img)
                _masks.append(msk)

        # preprocess
        processed_images = []
        processed_masks = []

        for img, msk, tfm in zip(_images, _masks, transforms):

            # Get images
            processed_img = np.clip((img / 255.0) * (msk[..., None] / 255.0) + bg_color * (1.0 - (msk[..., None] / 255.0)), 0, 1)
            processed_img_th = torch.from_numpy(processed_img).float().permute(2,0,1)
            processed_img_s1 = tfm.apply_to_tensor(processed_img_th[None], {'mode': 'bilinear', 'padding_mode': 'border'}).squeeze(0)
            processed_images.append(processed_img_s1)
            
            # Get masks
            processed_msk_th = torch.from_numpy(msk) > 0.5
            processed_msk = tfm.apply_to_tensor(processed_msk_th[None, None], {'mode': 'nearest'}).squeeze(0).squeeze(0)
            processed_masks.append(processed_msk)

        processed_images = torch.stack(processed_images, 0).unsqueeze(0)
        processed_masks = torch.stack(processed_masks, 0)
        
        return processed_images.to(self.device), processed_masks.to(self.device)

    @torch.no_grad()
    def tokenize_images_stage_1(self, images_wbg):
        """
        images_wbg: torch.Tensor: [B=1, V, 3, H, W], white background (for Pi3)

        pi3_dino_tokens: [B, V, 1369, 1024]
        """
        # ============ get dino features for Pi3 ============ #
        B, V, _, H, W = images_wbg.shape
        images_wbg = (images_wbg.reshape(B*V, -1, H, W) - self.rgb_mean.to(images_wbg)[:, None, None]) / self.rgb_std.to(images_wbg)[:, None, None]
        pi3_dino_features = self.models['pi3_dinov2'](images_wbg, is_training=True)["x_norm_patchtokens"]
        pi3_dino_tokens = pi3_dino_features.reshape(B, V, -1, 1024)         # [B, V, 1369, 1024]
        # if uncond:
        #     # print(f'[DEBUG] using uncond')
        #     data_batch['pi3_dino_tokens'] = torch.zeros(B, V, (H//14) * (W//14), 1024, device=cond_rgb_imgs.device, dtype=cond_rgb_imgs.dtype)

        return pi3_dino_tokens

    @torch.no_grad()
    def tokenize_images_stage_2(self, images_bbg):
        """
        images_bbg: torch.Tensor: [V, 3, H, W], black background (for Trellis)

        trellis_dino_tokens: ...
        """
        V, _, H, W = images_bbg.shape
        images_bbg = (images_bbg - self.rgb_mean.to(images_bbg)[:, None, None]) / self.rgb_std.to(images_bbg)[:, None, None]

        trellis_dino_features = self.models['dinov2'](images_bbg, is_training=True)['x_prenorm']
        trellis_dino_tokens = thF.layer_norm(trellis_dino_features, trellis_dino_features.shape[-1:])
        return trellis_dino_tokens

    @torch.no_grad()
    def sample_stage_1(self, pi3_dino_tokens, masks):
        """
        pi3_dino_tokens: [B, V, 1369, 1024]
        """

        device = self.device
        steps = self.steps_stage_1
        rescale_t = self.rescale_t
        sigma_min = self.sigma_min
        cfg_interval = self.cfg_interval
        cfg_strength = self.cfg_strength

        ss_x = torch.randn(1, 8, 16, 16, 16).to(device)
        im_x = pi3_dino_tokens.to(device)

        B, V, T, D = im_x.shape

        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_pairs = list((t_seq[i], t_seq[i + 1]) for i in range(steps))
        # ret = {"ss_xs": None, "pred_x_t": [], "pred_x_0": []}
        for t, t_prev in tqdm(t_pairs, desc="Sampling", disable=False):

            # out = self.ss_x_once(model, ss_x, t, t_prev, cond, **kwargs)
            t_for_input = torch.tensor([1000 * t] * ss_x.shape[0], device=ss_x.device, dtype=torch.float32)
            
            # cond_pred_ss_v, cond_pred_im_v = model.predict_velocity_points_cams(ss_x, im_x, t_for_input, data_batch['rgb_latent'], data_batch['cond_tokens'])
            cond_pred_ss_velo, local_xyz_img, pred_c2ws, world_xyz_img, align_pose, align_scale = self.models['mix3r_core'].predict_velocity_points_cams(ss_x, im_x, t_for_input)
            # pred_ss_velo:     [B, 8, 16, 16, 16]
            # local_points:     [B, V, H, W, 3]
            # camera_poses:     [B, V, 4, 4] (c2w)
            # world_points:     [B, V, H, W, 3]
            # pose:             [B, 4, 4]
            # scale:            [B, 1]
            world_xyz_img_aligned = torch.einsum('bij,bvhwj->bvhwi', align_pose[:, :3, :3], world_xyz_img) + align_pose[:, :3, 3][:, None, None, None]  # [B, V, H, W, 3]
            world_xyz_img_aligned = world_xyz_img_aligned * align_scale[:, None, None, None]
            world_xyz_img_aligned = world_xyz_img_aligned.permute(0, 1, 4, 2, 3)
            
            if (cfg_strength > 0) and (cfg_interval[0] <= t) and (t <= cfg_interval[1]):
                uncond_pred_ss_velo, _, _, _, _, _ = self.models['mix3r_core'].predict_velocity_points_cams(ss_x, torch.zeros_like(im_x), t_for_input)
                pred_ss_v = (1 + cfg_strength) * cond_pred_ss_velo - cfg_strength * uncond_pred_ss_velo
            else:
                pred_ss_v = cond_pred_ss_velo
            
            pred_ss_eps = (1 - t) * pred_ss_v + ss_x
            pred_ss_x_0 = (1 - sigma_min) * ss_x - (sigma_min + (1 - sigma_min) * t) * pred_ss_v
            pred_ss_x_prev = ss_x - (t - t_prev) * pred_ss_v

            out = {"pred_ss_x_prev": pred_ss_x_prev, "pred_ss_x_0": pred_ss_x_0}
            ss_x = out['pred_ss_x_prev']

            # ret.pred_x_t.append(out.pred_x_prev)
            # ret.pred_x_0.append(out.pred_x_0)

        coords = torch.argwhere(self.models['sparse_structure_decoder'](ss_x)>0)[:, -3:].int()
        
        

        # get cam parameters (visualize only)
        all_cam_Ks = local_xyz_img_to_K_lstsq(local_xyz_img, masks[None]).squeeze(0)    # [B, V, 3, 3]
        all_cam_c2ws = torch.einsum('bij,bvjk->bvik', align_pose, pred_c2ws)            # [B, V, 4, 4]
        all_cam_c2ws[:, :, :3, 3] *= align_scale[:, None]   # [B, V, 3] * [B, None, 1] => [B, V, 3]
        all_cam_w2cs = torch.linalg.inv(all_cam_c2ws).squeeze(0)
        # all_cam_R = all_cam_w2cs[:, :, :3, :3]  # [B, V, 3, 3]
        # all_cam_T = all_cam_w2cs[:, :, :3, 3]   # [B, V, 3]

        # H, W = local_xyz_img.shape[2], local_xyz_img.shape[3]
        # all_cams = []
        # K_list_for_vis = []
        # c2w_list_for_vis = []
        # for view_id in range(V):
        #     all_cams.append({
        #         'K': all_cam_K[0][view_id].tolist(),
        #         'R': all_cam_R[0][view_id].tolist(),
        #         'T': all_cam_T[0][view_id].tolist(),
        #         'H': H,
        #         'W': W,
        #     })

        #     K_list_for_vis.append(all_cam_K[0][view_id].cpu().numpy())
        #     c2w_list_for_vis.append(all_cam_c2ws[0][view_id].cpu().numpy())
            
        # with open(os.path.join(vis_path, 'pred_cams.json'), 'w') as f:
        #     json.dump(all_cams, f, indent=4)

        # cam_v, cam_f, cam_c = gen_camera_set_visualization(K_list=K_list_for_vis, c2w_list=c2w_list_for_vis, H=H, W=W, cone_height=0.15)
        # write_ply(os.path.join(vis_path, 'pred_cams_vis.ply'), cam_v, cam_f, v_color=cam_c)


        # local_xyz_img_scaled = local_xyz_img * align_scale[:, None, None, None]     # [B, V, H, W, 3]
        # B, V, H, W, _ = local_xyz_img_scaled.shape
        # uv_grid = make_pixel_uvs(H, W, homogeneous=True)    # [H, W, 3]
        # uv_grid = torch.from_numpy(uv_grid).float().cuda()  # [H, W, 3]
        # unproj_local_proj_img = torch.einsum('bvij,hwj->bvhwi', torch.linalg.inv(cam_K), uv_grid)   # [B, V, H, W, 3], the final dim is (x/z, y/z, z)
        # unproj_local_xyz_img = unproj_local_proj_img * local_xyz_img_scaled[..., [2]]               # [B, V, H, W, 3]
        # unproj_world_xyz_img = torch.einsum('bvij, bvhwj -> bvhwi', cam_c2ws[..., :3, :3], unproj_local_xyz_img) + cam_c2ws[..., :3, 3][:, :, None, None]
        # unproj_world_xyz_img = unproj_world_xyz_img.permute(0, 1, 4, 2, 3)  # [B, V, 3, H, W]

        # rgb_img = data_batch['rgb_images'][0]
        # xyz_msk = data_batch['xyz_masks' ][0]        # [V, 518, 518], bool
        # xyz_img_gt = data_batch['xyz_images'][0]      # [V, 3, H, W]
        xyz_img_pred = world_xyz_img_aligned.squeeze(0)         # [V, 3, H, W]
        # unproj_xyz_img_pred = unproj_world_xyz_img[0]       # [V, 3, H, W]
        # local_xyz_img_pred = local_xyz_img[0].permute(0,3,1,2)  # [V, 4, H, W]

        posmap2normal = Posmap2Normal().to(self.device)
        nml_img_pred = posmap2normal(xyz_img_pred.contiguous(), masks)
        all_pcds = []
        for view_id_local in range(xyz_img_pred.shape[0]):
            
            msk = masks[view_id_local]

            xyz_pcd_pred = xyz_img_pred[view_id_local][:, msk].t()
            nml_pcd_pred = nml_img_pred[view_id_local][:, msk].t()

            # rgb_pcd = (rgb_img[view_id_local][:, msk].t().clip(0,1) * 255).byte()

            all_pcds.append({
                'v': xyz_pcd_pred.cpu().numpy(),
                # 'v_color': rgb_pcd.cpu().numpy(),
                'v_normal': nml_pcd_pred.cpu().numpy(),
            })

            # write_ply(os.path.join(vis_path, f'xyz_pcd_gt_{view_id_local}_{view_id_ori}.ply'),   xyz_pcd_gt,   v_normal=nml_pcd_gt)
            # write_ply(os.path.join(vis_path, f'xyz_pcd_pred_{view_id_local}_{view_id_ori}.ply'), xyz_pcd_pred.cpu().numpy(), v_color=rgb_pcd.cpu().numpy(), v_normal=nml_pcd_pred.cpu().numpy())
            # write_ply(os.path.join(vis_path, f'local_xyz_pcd_pred_{view_id_local}_{view_id_ori}.ply'), local_xyz_pcd_pred.cpu().numpy(), v_color=rgb_pcd.cpu().numpy(), v_normal=local_nml_pcd_pred.cpu().numpy())
            # write_ply(os.path.join(vis_path, f'unproj_xyz_pcd_pred_{view_id_local}_{view_id_ori}.ply'), unproj_xyz_pcd_pred.cpu().numpy(), v_color=rgb_pcd.cpu().numpy(), v_normal=unproj_nml_pcd_pred.cpu().numpy())

        

        return coords, xyz_img_pred, all_pcds, all_cam_Ks, all_cam_w2cs

        # nml_img_gt = posmap2normal(xyz_img_gt.contiguous(), xyz_msk)
        nml_img_pred = posmap2normal(xyz_img_pred.contiguous(), xyz_msk)
        # local_nml_img_pred = posmap2normal(local_xyz_img_pred.contiguous(), xyz_msk)
        # unproj_nml_img_pred = posmap2normal(unproj_xyz_img_pred.contiguous(), xyz_msk)

        # breakpoint()
        for view_id_local, view_id_ori in enumerate(data_batch['view_ids'][0]):
            
            msk = xyz_msk[view_id_local]

            # xyz_pcd_gt   = xyz_img_gt[view_id_local][:, msk].t()
            # nml_pcd_gt   = nml_img_gt[view_id_local][:, msk].t()

            xyz_pcd_pred = xyz_img_pred[view_id_local][:, msk].t()
            nml_pcd_pred = nml_img_pred[view_id_local][:, msk].t()

            # local_xyz_pcd_pred = local_xyz_img_pred[view_id_local][:, msk].t()
            # local_nml_pcd_pred = local_nml_img_pred[view_id_local][:, msk].t()

            # unproj_xyz_pcd_pred = unproj_xyz_img_pred[view_id_local][:, msk].t()
            # unproj_nml_pcd_pred = unproj_nml_img_pred[view_id_local][:, msk].t()

            rgb_pcd = (rgb_img[view_id_local][:, msk].t().clip(0,1) * 255).byte()

            # write_ply(os.path.join(vis_path, f'xyz_pcd_gt_{view_id_local}_{view_id_ori}.ply'),   xyz_pcd_gt,   v_normal=nml_pcd_gt)
            write_ply(os.path.join(vis_path, f'xyz_pcd_pred_{view_id_local}_{view_id_ori}.ply'), xyz_pcd_pred.cpu().numpy(), v_color=rgb_pcd.cpu().numpy(), v_normal=nml_pcd_pred.cpu().numpy())
            # write_ply(os.path.join(vis_path, f'local_xyz_pcd_pred_{view_id_local}_{view_id_ori}.ply'), local_xyz_pcd_pred.cpu().numpy(), v_color=rgb_pcd.cpu().numpy(), v_normal=local_nml_pcd_pred.cpu().numpy())
            # write_ply(os.path.join(vis_path, f'unproj_xyz_pcd_pred_{view_id_local}_{view_id_ori}.ply'), unproj_xyz_pcd_pred.cpu().numpy(), v_color=rgb_pcd.cpu().numpy(), v_normal=unproj_nml_pcd_pred.cpu().numpy())

            xyz_img_for_cond = xyz_img_pred[view_id_local].permute(1,2,0)
            nml_img_for_cond = nml_img_pred[view_id_local].permute(1,2,0)

            xyz_img_for_cond[~msk] = 0
            nml_img_for_cond[~msk] = 0

            rgb_image_for_cond = rgb_img[view_id_local].permute(1,2,0)

            write_rgb(os.path.join(inp_view_cond_dir, f'rgb_img_for_cond_{view_id_local}_{view_id_ori}.png'), (rgb_image_for_cond * 255).byte().cpu().numpy())
            write_rgb_exr(os.path.join(inp_view_cond_dir, f'xyz_img_for_cond_{view_id_local}_{view_id_ori}.exr'), xyz_img_for_cond.cpu().numpy())
            write_rgb_exr(os.path.join(inp_view_cond_dir, f'nml_img_for_cond_{view_id_local}_{view_id_ori}.exr'), nml_img_for_cond.cpu().numpy())


    @torch.no_grad()
    def sample_stage_2(self, s1_coords, s1_xyz_images, s2_rgb_images, s2_xyz_masks, s1_transforms: List[RecordedImgTransform], s2_transforms: List[RecordedImgTransform]):
        """
        s1_coords: [N, 3]
        s1_xyz_images: [V, 3, H, W]
        s2_rgb_images: [V, 3, H, W]
        s2_xyz_masks: [V, H, W]
        """

        s2_xyz_images = []
        for vid, (s1_transform, s2_transform) in enumerate(zip(s1_transforms, s2_transforms)):
            s1_to_s2_transform = s2_transform.compose(s1_transform.inverse())
            s2_xyz_img = s1_to_s2_transform.apply_to_tensor(s1_xyz_images[[vid]], {'mode': 'nearest'})
            s2_xyz_images.append(s2_xyz_img)
        s2_xyz_images = torch.cat(s2_xyz_images, 0) # [V, 3, H, W]

        # for vid in range(len(s2_xyz_images)):
        #     write_rgb_exr(f'debug_{vid}_xyz.exr', s2_xyz_images[vid].permute(1,2,0).cpu().numpy())
        #     write_rgb(f'debug_{vid}_rgb.png', (s2_rgb_images[vid]* 255).byte().permute(1,2,0).cpu().numpy())
        #     write_grayscale(f'debug_{vid}_msk.png', (s2_xyz_masks[vid].byte() * 255).cpu().numpy())

        pos_cond = self.tokenize_images_stage_2(s2_rgb_images)  # [V, 1374, 1024]
        neg_cond = torch.zeros_like(pos_cond[:1])               # [1, 1374, 1024]

        coords = torch.nn.functional.pad(s1_coords, (1,0), value=0)

        ### sample slat ###
        # Sample structured latent
        noise = sp.SparseTensor(
            feats=torch.randn(coords.shape[0], self.models['masked_slat_flow'].in_channels).cuda(),
            coords=coords,
        )
        slat_x = noise

        # a test run to get downsampled coords
        with torch.no_grad():
            # test run
            tmp_h = self.models['masked_slat_flow'].input_layer(slat_x).type(self.models['masked_slat_flow'].dtype)
            tmp_t_for_input = torch.tensor([1000 * 0] * slat_x.shape[0], device=slat_x.device, dtype=torch.float32)
            tmp_t_emb = self.models['masked_slat_flow'].t_embedder(tmp_t_for_input)
            tmp_t_emb = tmp_t_emb.type(self.models['masked_slat_flow'].dtype)
            for block in self.models['masked_slat_flow'].input_blocks: # 2 blocks: [SparseResBlock3d, SparseResBlock3d (downsample)] 
                tmp_h = block(tmp_h, tmp_t_emb)
            coords_ds = tmp_h.coords   # should be the coords after the input blocks, shape [T_ss, 4], resolution 32
            torch.cuda.empty_cache()

            xyz_patchified = rearrange(s2_xyz_images, 'v c (h1 ph) (w1 pw) -> v (h1 w1) (ph pw) c', ph=14, pw=14) # [V, 1369, 196, 3]
            msk_patchified = rearrange(s2_xyz_masks, 'v (h1 ph) (w1 pw) -> v (h1 w1) (ph pw)', ph=14, pw=14)     # [V, 1369, 196]
            msk_of_patches = msk_patchified.sum(-1) > 0     # [V, 1369]

            attn_scale = 5.0
            attn_bias_all = []
            for vid in range(xyz_patchified.shape[0]):
                torch.cuda.empty_cache()
                xyz_patches_perview = xyz_patchified[vid][msk_of_patches[vid]]    # [T_im, P, 3]
                msk_patches_perview = msk_patchified[vid][msk_of_patches[vid]]    # [T_im, P]

                point_count_perview_fg = get_pervoxel_point_count_chunks(coords_ds[:, 1:], 32, xyz_patches_perview, msk_patches_perview, 1.0)
                # point_count:      [T_ss, T_im_v]
                point_count_perview = torch.zeros(point_count_perview_fg.shape[0], 1369, dtype=torch.double).cuda()
                point_count_perview[:, msk_of_patches[vid]] = point_count_perview_fg.to(torch.double)    # put back point count
                # point_count_perview: [T_im, 1369]
                point_count_perview_max = point_count_perview.max(-1).values    # [T_ss], number of points related
                point_count_perview_sum = point_count_perview.sum(-1)           # [T_ss], number of points related
                point_count_perview_num = (point_count_perview > 0).double().sum(-1)     # [T_ss], number of patches related
                point_count_perview_mean = point_count_perview_sum / point_count_perview_num     # [T_ss], avg points per patch
                # point_count_mean = point_count[point_count > 0].float().mean()
                attn_bias_perview = (point_count_perview.float() - point_count_perview_mean.float()[:, None]) / (point_count_perview_max[:, None] - point_count_perview_mean[:, None]) * attn_scale
                attn_bias_perview[torch.isnan(attn_bias_perview)] = 0
                attn_bias_perview[attn_bias_perview < 0] = 0

                attn_bias_register = torch.zeros(attn_bias_perview.shape[0], 5, device=attn_bias_perview.device, dtype=attn_bias_perview.dtype)
                attn_bias = torch.cat([attn_bias_register, attn_bias_perview], dim=-1)

                # pad
                T_ss, T_im = attn_bias.shape
                attn_bias = attn_bias[None, None].expand(1, 16, -1, -1)
                if T_im % 8 != 0:
                    pad_im = 8 - (T_im - (T_im // 8 * 8))
                    attn_bias = torch.nn.functional.pad(attn_bias, (0, pad_im))
                if T_ss % 8 != 0:
                    pad_ss = 8 - (T_ss - (T_ss // 8 * 8))
                    attn_bias = torch.nn.functional.pad(attn_bias, (0, 0, 0, pad_ss))
                attn_bias = attn_bias.contiguous().half()
                attn_bias = attn_bias[..., :T_ss, :T_im]

                attn_bias_all.append(attn_bias)
            
        # discard bg tokens
        # pos_cond: [V, 1374, 1024]
        # neg_cond: [1, 1374, 1024]
        # msk_of_patches: [V, 1369]
        # pos_cond_register = pos_cond[:, :5] # [V, 5, 1024]
        # pos_cond_imgpatch = pos_cond[:, 5:] # [V, 1369, 1024]
        # pos_cond_all_views = []
        # for vid in range(pos_cond_imgpatch.shape[0]):
        #     pos_cond_masked_perview = pos_cond_imgpatch[vid, msk_of_patches[vid]]
        #     pos_cond_perview = torch.cat([pos_cond_register[vid],
        #                                   pos_cond_masked_perview], dim=0)[None]
        #     pos_cond_all_views.append(pos_cond_perview)

        # inclusion over
        steps = self.steps_stage_2
        rescale_t = self.rescale_t
        sigma_min = self.sigma_min
        cfg_interval = self.cfg_interval
        cfg_strength = self.cfg_strength

        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_pairs = list((t_seq[i], t_seq[i + 1]) for i in range(steps))

        with torch.no_grad():
            for flow_step, (t, t_prev) in enumerate(tqdm(t_pairs, desc="Sampling", disable=False)):

                # out = self.ss_x_once(model, ss_x, t, t_prev, cond, **kwargs)
                t_for_input = torch.tensor([1000 * t] * slat_x.shape[0], device=slat_x.device, dtype=torch.float32)
                
                cond_idx = flow_step % pos_cond.shape[0]
                # shape test
                # slat_x: SparseTensor, shape [1, 8], feats.shape: [N, 8], coords.shape: [N, 4]
                # t_for_input: [1,]
                # pos_cond: [V, 1024, 8]
                # neg_cond: [1, 1024, 8]
                if t >= cfg_interval[0] and t <= cfg_interval[1]:
                    cond_velo = self.models['masked_slat_flow'](slat_x, t_for_input, pos_cond[cond_idx:cond_idx+1], attn_bias_all[cond_idx])
                    uncond_velo = self.models['masked_slat_flow'](slat_x, t_for_input, neg_cond)
                    velo = cond_velo + cfg_strength * (cond_velo - uncond_velo)
                else:
                    velo = self.models['masked_slat_flow'](slat_x, t_for_input, pos_cond[cond_idx:cond_idx+1], attn_bias_all[cond_idx])
                slat_x = slat_x - (t - t_prev) * velo

            slat_x = slat_x * self.slat_std.to(slat_x.feats) + self.slat_mean.to(slat_x.feats)
            mesh, slat_dec = self.models['slat_decoder_mesh'](slat_x)
            gs = self.models['slat_decoder_gs'](slat_x)

            return {'mesh': mesh[0], 'gs': gs[0], 'slat_coords': slat_x.coords.cpu().numpy(), 'slat_feats': slat_x.feats.cpu().numpy()}

        # write_ply(os.path.join(output_dir, item_id_and_sha256, 'sample_mesh_perviewbias.ply'),
        #         mesh[0].vertices.cpu().numpy(),
        #         mesh[0].faces.cpu().numpy(),
        #         v_color=(mesh[0].vertex_attrs.cpu().numpy()[:, :3] * 255).astype(np.uint8))

        # np.savez(os.path.join(output_dir, item_id_and_sha256, 'sample_slat_perviewbias.npz'), feats=slat_x.feats.cpu().numpy(), coords=slat_x.coords.cpu().numpy())

    def run_pregen_camest(self, images):
        # s0: a usual recenter crop
        s0_images_wbg, s2_images_bbg, s0_masks, s2_masks, s0_transforms, s2_transforms = self.preprocess_images(images, recenter=True)
        pi3_dino_tokens = self.tokenize_images_stage_1(s0_images_wbg)
        s0_coords, s0_xyz_images, all_pcds, all_cam_Ks, all_cam_w2cs = self.sample_stage_1(pi3_dino_tokens, s0_masks)

        world_origin = torch.zeros(4).to(all_cam_w2cs)
        world_origin[3] = 1.
        world_origin_camera = torch.einsum('bij,j->bi', all_cam_w2cs, world_origin)[..., :3]
        world_origin_screen = torch.einsum('bij,bj->bi', all_cam_Ks, world_origin_camera)
        world_origin_screen = world_origin_screen[..., :2] / world_origin_screen[..., [2]]
        world_origin_screen = world_origin_screen.tolist()

        # s1: all looking at the origin
        s1_transforms = []
        for vid in range(len(world_origin_screen)):
            dx = world_origin_screen[vid][0] - s0_transforms[vid].newsize[0] / 2
            dy = world_origin_screen[vid][1] - s0_transforms[vid].newsize[1] / 2
            recenter_tfm = RecordedImgTransform({'left': dx, 'right': -dx, 'top': dy, 'bottom': -dy},
                                                s0_transforms[vid].newsize,
                                                s0_transforms[vid].newsize)
            s1_transforms.append(recenter_tfm.compose(s0_transforms[vid]))

        s1_images_wbg, s1_masks = self.preprocess_images_given_transform(1.0, s1_transforms, images)

        return s0_coords, s0_images_wbg, s1_images_wbg, s2_images_bbg, s0_masks, s1_masks, s2_masks, s0_transforms, s1_transforms, s2_transforms

    def run(self, images, export_path, seed):
        if seed is not None:
            torch.manual_seed(seed)

        os.makedirs(export_path, exist_ok=True)

        s0_coords, s0_images_wbg, s1_images_wbg, s2_images_bbg, s0_masks, s1_masks, s2_masks, s0_transforms, s1_transforms, s2_transforms = self.run_pregen_camest(images)

        # # debug
        # s0_img_debug = (s0_images_wbg[0] * 255).byte().cpu().numpy()
        # s1_img_debug = (s1_images_wbg[0] * 255).byte().cpu().numpy()
        # s2_img_debug = (s2_images_bbg[0] * 255).byte().cpu().numpy()
        # s0_img_debug = rearrange(s0_img_debug, 'v c h w -> h (v w) c')
        # s1_img_debug = rearrange(s1_img_debug, 'v c h w -> h (v w) c')
        # s2_img_debug = rearrange(s2_img_debug, 'v c h w -> h (v w) c')

        # write_rgb(os.path.join(export_path, 'debug_s0_images.png'), s0_img_debug)
        # write_rgb(os.path.join(export_path, 'debug_s1_images.png'), s1_img_debug)
        # write_rgb(os.path.join(export_path, 'debug_s2_images.png'), s2_img_debug)

        # s1_images_wbg, s2_images_bbg, s1_masks, s2_masks, s1_transforms, s2_transforms = self.preprocess_images(images, recenter=recenter)
        # write_rgb('debug.png', (s1_images_wbg[0,3].permute(1,2,0) * 255).byte().cpu().numpy())
        # write_rgb('debug_bbg.png', (s2_images_bbg[0,3].permute(1,2,0) * 255).byte().cpu().numpy())
        pi3_dino_tokens = self.tokenize_images_stage_1(s1_images_wbg)
        s1_coords, s1_xyz_images, all_pcds, _, _ = self.sample_stage_1(pi3_dino_tokens, s1_masks)
        out = self.sample_stage_2(s1_coords, s1_xyz_images, s2_images_bbg[0], s2_masks, s1_transforms, s2_transforms)
        
        scaled_coords = (s0_coords.cpu().numpy() + 0.5) / 64 - 0.5
        scaled_voxel_c, scaled_voxel_f, _ = get_voxel_visualization(scaled_coords, 1/64)
        write_ply(os.path.join(export_path, 'debug_scaled_voxels_s0.ply'), scaled_voxel_c, scaled_voxel_f)
        write_ply(os.path.join(export_path, 'debug_scaled_coords_s0.ply'), scaled_coords)

        scaled_coords = (s1_coords.cpu().numpy() + 0.5) / 64 - 0.5
        scaled_voxel_c, scaled_voxel_f, _ = get_voxel_visualization(scaled_coords, 1/64)
        write_ply(os.path.join(export_path, 'debug_scaled_voxels_s1.ply'), scaled_voxel_c, scaled_voxel_f)
        write_ply(os.path.join(export_path, 'debug_scaled_coords_s1.ply'), scaled_coords)

        write_ply(os.path.join(export_path, 'sample_mesh_perviewbias.ply'),
            out['mesh'].vertices.cpu().numpy(),
            out['mesh'].faces.cpu().numpy(),
            v_color=(out['mesh'].vertex_attrs.cpu().numpy()[:, :3] * 255).astype(np.uint8))
        out['gs'].save_ply(os.path.join(export_path, 'out_gs.ply'))

        np.savez(os.path.join(export_path, 'slat.npz'), coords=out['slat_coords'], feats=out['slat_feats'])

        for pcd_i, pcd_dict in enumerate(all_pcds):
            write_ply(os.path.join(export_path, f'out_pcd_{pcd_i}.ply'), **pcd_dict)

        align_s = 1.0
        align_R = torch.eye(3)
        align_T = torch.zeros(3)

        render_extrs = []
        render_intrs = []
        for vid_j in range(4):
            vid = vid_j / 4 * 180
            r = 2.
            campos = r * np.array([np.cos(2 * vid / 180 * np.pi + np.pi / 2), np.sin(2 * vid / 180 * np.pi + np.pi / 2), 0.5])
            uni_cam = UnifiedCamera.from_lookat(campos, [0,0,0], [0,0,1], 512, 512, fov_x=30, fov_mode='deg')
            extr = np.eye(4)
            extr[:3, :3] = uni_cam.R
            extr[:3,  3] = uni_cam.T
            intr = uni_cam.K.copy()
            intr[:2] /= 512
            #
            extr = torch.from_numpy(extr).float()
            c2w = torch.linalg.inv(extr)
            c2w[:3, 3] -= align_T
            c2w[:3] = align_R @ c2w[:3]
            c2w[:3, 3] /= align_s
            extr = torch.linalg.inv(c2w)
            intr = torch.from_numpy(intr).float()

            render_extrs.append(extr.cuda())
            render_intrs.append(intr.cuda())

        with torch.no_grad():
            renders = render_multiview(out['gs'], render_extrs, render_intrs, 512, bg_color=(1, 1, 1), ssaa=1)['color']

        concat_frame = np.concatenate(renders, 1)
        write_rgb(os.path.join(export_path, f'render.png'), concat_frame)